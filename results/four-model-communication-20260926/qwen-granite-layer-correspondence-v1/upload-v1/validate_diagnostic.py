"""CPU-only decoder for the direct Qwen-to-Granite diagnostic evidence.

This module deliberately accepts already-retrieved bytes.  It never opens source
tensors, imports torch/transformers, initializes CUDA, or accesses the network.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Never, cast

FLAGS = (
    "quality_certified",
    "qualification_allowed",
    "route_qualified",
    "promotion_allowed",
    "winner_selected",
)
STAT_KEYS = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
BASELINE = [round(target * 35 / 39) for target in range(40)]
SCHEMA = "qwen-granite-layer-diagnostic-config/v1"
EDGE = "qwen3_to_granite"
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
SOURCE_MANIFEST = "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
TARGET_MANIFEST = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
CODE_FILES = {
    "audit_driver.py", "launch_diagnostic.py", "validate_diagnostic.py",
    "collect_diagnostic.py", "layer_metrics.py", "mesh_architectures.py",
    "mesh_rendering.py", "roster_runtime.py", "transfer_runtime.py",
    "continuation_scoring.py", "selected_layer_training.py",
}


class DiagnosticValidationError(ValueError):
    """Evidence does not satisfy the frozen diagnostic contract."""


def _fail(message: str) -> Never:
    raise DiagnosticValidationError(message)


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(name) is not False for name in FLAGS):
        _fail(f"{label} certification flags changed")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _trace_digest(prefix_ids: list[int]) -> str:
    raw = json.dumps([prefix_ids], sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _json(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiagnosticValidationError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        _fail(f"{label} must be a JSON object")
    return value


def _finite(value: Any, label: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            _fail(f"{label} contains nonfinite values")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite(item, f"{label}.{key}")
        return
    if isinstance(value, Sequence):
        for index, item in enumerate(value):
            _finite(item, f"{label}[{index}]")
        return
    _fail(f"{label} contains an unsupported value")


def _matrix(value: Any, rows: int, columns: int, label: str, *, nullable: bool = True) -> None:
    if not isinstance(value, list) or len(value) != rows:
        _fail(f"{label} row geometry changed")
    for row in value:
        if not isinstance(row, list) or len(row) != columns:
            _fail(f"{label} column geometry changed")
        for item in row:
            if item is None and nullable:
                continue
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                _fail(f"{label} contains an invalid score")


def _map_object(value: Any, strategy: str, fit_documents: int, label: str) -> list[int]:
    if not isinstance(value, dict):
        _fail(f"{label} mapping is missing")
    mapping = value.get("source_by_target")
    if (value.get("strategy") != strategy or value.get("source_layers") != 36
            or value.get("target_layers") != 40
            or value.get("train_documents") != fit_documents
            or not isinstance(mapping, list) or len(mapping) != 40
            or any(isinstance(item, bool) or not isinstance(item, int)
                   or item < 0 or item >= 36 for item in mapping)):
        _fail(f"{label} mapping contract changed")
    return mapping


def _independent(matrix: list[list[float]]) -> list[int]:
    return [max(range(36), key=lambda source: (matrix[source][target], -source))
            for target in range(40)]


def _monotone(matrix: list[list[float]]) -> list[int]:
    states = [(matrix[source][0], (source,)) for source in range(36)]
    for target in range(1, 40):
        next_states: list[tuple[float, tuple[int, ...]]] = []
        for source in range(36):
            candidates = [(score + matrix[source][target], path + (source,))
                          for score, path in states[:source + 1]]
            best = max(score for score, _ in candidates)
            next_states.append((best, min(path for score, path in candidates if score == best)))
        states = next_states
    best = max(score for score, _ in states)
    return list(min(path for score, path in states if score == best))


def _selection_scores(probe: Mapping[str, Any]) -> list[list[float]]:
    masks = probe.get("fit_channel_defined")
    if not isinstance(masks, dict):
        _fail("inner support mask is missing")
    for kind in ("k", "v"):
        mask = masks.get(kind)
        if not isinstance(mask, list) or len(mask) != 40 or any(type(item) is not bool for item in mask):
            _fail("inner support mask geometry changed")
        _matrix(probe.get(f"{kind}_r2"), 36, 40, f"inner {kind} R2")
        anchors = probe.get(f"anchor_{kind}_r2")
        if not isinstance(anchors, list) or len(anchors) != 40:
            _fail(f"inner {kind} anchor geometry changed")
        for target, defined in enumerate(mask):
            values = [probe[f"{kind}_r2"][source][target] for source in range(36)]
            if defined:
                if anchors[target] is None or any(value is None for value in values):
                    _fail("informative inner channel is null")
            elif anchors[target] is not None or any(value is not None for value in values):
                _fail("FIT-constant inner channel is not null")
    return [[sum(
        (float(probe[f"{kind}_r2"][source][target])
         - float(probe[f"anchor_{kind}_r2"][target])) if masks[kind][target] else 0.0
        for kind in ("k", "v")) / 2.0 for target in range(40)] for source in range(36)]


def _validate_resource(row: Any, protocol: Mapping[str, Any], pid: int, *, admission: bool) -> tuple[int, float]:
    if not isinstance(row, dict):
        _fail("resource row is missing")
    gpu, host = row.get("gpu"), row.get("host_memory")
    processes = row.get("processes")
    allocator = row.get("allocator")
    if (not isinstance(gpu, dict) or gpu.get("uuid") != protocol.get("gpu_uuid")
            or type(gpu.get("total_bytes")) is not int or gpu["total_bytes"] <= 0
            or type(gpu.get("free_bytes")) is not int or not 0 <= gpu["free_bytes"] <= gpu["total_bytes"]
            or not isinstance(host, dict) or not isinstance(processes, list)
            or any(not isinstance(item, dict) or item.get("pid") != pid
                   or type(item.get("used_bytes")) is not int or item["used_bytes"] < 0
                   for item in processes)
            or row.get("own_bytes") != sum(item["used_bytes"] for item in processes)
            or row.get("own_bytes", -1) > 43 << 30
            or host.get("available_bytes", -1) < 64 << 30
            or host.get("process_rss_bytes", 65 << 30) > 64 << 30
            or row.get("free_disk_bytes", -1) < 30 << 30
            or (admission and gpu.get("free_bytes", -1) < 50 << 30)):
        _fail("resource bounds or owner identity changed")
    if (not isinstance(allocator, dict)
            or set(allocator) != {"allocated_bytes", "reserved_bytes",
                                  "max_allocated_bytes", "max_reserved_bytes"}
            or any(type(value) is not int or value < 0 for value in allocator.values())
            or allocator["allocated_bytes"] > allocator["reserved_bytes"]
            or allocator["allocated_bytes"] > allocator["max_allocated_bytes"]
            or allocator["reserved_bytes"] > allocator["max_reserved_bytes"]
            or allocator["max_allocated_bytes"] > allocator["max_reserved_bytes"]
            or allocator["reserved_bytes"] > 44 << 30
            or allocator["max_reserved_bytes"] > 44 << 30):
        _fail("allocator resource bounds changed")
    if admission:
        if processes != [] or row.get("own_bytes") != 0 or any(allocator.values()):
            _fail("admission resource row contains an initialized GPU owner")
    elif (len(processes) != 1 or processes[0].get("pid") != pid
          or processes[0].get("used_bytes", 0) <= 0 or row["own_bytes"] <= 0):
        _fail("runtime resource row lacks exactly one positive owned GPU process")
    unix = row.get("unix")
    if isinstance(unix, bool) or not isinstance(unix, (int, float)):
        _fail("resource timestamp changed")
    _finite(row, "resource row")
    return gpu["total_bytes"], float(unix)


def _validate_protocol(protocol: Mapping[str, Any], edge: Mapping[str, Any]) -> list[dict[str, Any]]:
    if (protocol.get("schema") != SCHEMA or protocol.get("edge") != EDGE
            or protocol.get("outer_timeout_seconds") != 900
            or protocol.get("inner_timeout_seconds") != 780
            or protocol.get("allocator_limit_bytes") != 44 << 30
            or protocol.get("process_ceiling_bytes") != 43 << 30
            or protocol.get("minimum_free_bytes") != 50 << 30
            or protocol.get("minimum_host_available_bytes") != 64 << 30
            or protocol.get("process_rss_ceiling_bytes") != 64 << 30
            or protocol.get("disk_reserve_bytes") != 30 << 30
            or protocol.get("runtime_timeout_seconds") != 780
            or protocol.get("cuda") != {"external_owner_baseline": []}):
        _fail("protocol resource contract changed")
    _false_flags(protocol, "protocol")
    code = protocol.get("code")
    if not isinstance(code, dict) or set(code) != CODE_FILES:
        _fail("exact code inventory changed")
    bindings = list(code.values()) + [protocol.get("data"), protocol.get("precision_helper")]
    for item in bindings:
        if (not isinstance(item, dict) or set(item) != {"path", "bytes", "sha256"}
                or type(item["bytes"]) is not int or item["bytes"] <= 0
                or not isinstance(item["path"], str) or not isinstance(item["sha256"], str)
                or len(item["sha256"]) != 64):
            _fail("code/data binding changed")
    if protocol["precision_helper"] != code["selected_layer_training.py"]:
        _fail("precision helper is not the bound selected-layer helper")
    source_spec, target_spec = edge.get("source_model_spec"), edge.get("target_model_spec")
    if (not isinstance(source_spec, dict) or not isinstance(target_spec, dict)
            or source_spec.get("identity") != SOURCE_IDENTITY
            or target_spec.get("identity") != TARGET_IDENTITY
            or source_spec.get("artifact_manifest", {}).get("manifest_sha256") != SOURCE_MANIFEST
            or target_spec.get("artifact_manifest", {}).get("manifest_sha256") != TARGET_MANIFEST):
        _fail("exact source/target model binding changed")
    if (edge.get("source_layers") != 36 or edge.get("target_layers") != 40
            or edge.get("fixed_source_layer_map") != BASELINE):
        _fail("edge geometry changed")
    cases = edge.get("cases")
    if not isinstance(cases, list) or len(cases) != 128:
        _fail("expected exactly 128 cases")
    ids = [case.get("case_id") for case in cases]
    articles = [case.get("article_sha256") for case in cases]
    if len(set(ids)) != 128 or len(set(articles)) != 128:
        _fail("case/article identities are not unique")
    expected_roles = ["fit"] * 32 + ["selection"] * 32 + ["validation"] * 64
    if [case.get("audit_split") for case in cases] != expected_roles:
        _fail("split roles or order changed")
    for case in cases:
        if (len(case.get("cka_positions", [])) != 128
                or len(set(case["cka_positions"])) != 128
                or len(case.get("probe_positions", [])) != 8
                or len(set(case["probe_positions"])) != 8):
            _fail("case position contract changed")
    return cases


def _validate_case(row: Mapping[str, Any], case: Mapping[str, Any], edge: Mapping[str, Any]) -> None:
    _false_flags(row, f"case {case['case_id']}")
    capture = case["capture"]["file"]
    expected_stat = case["source_current_stat"]["stat"]
    if (row.get("case_id") != case["case_id"]
            or row.get("article_sha256") != case["article_sha256"]
            or row.get("audit_split") != case["audit_split"]
            or row.get("positions") != case["cka_positions"]
            or row.get("source_file") != {"path": capture["path"], "bytes": capture["bytes"],
                                           "historical_sha256_lineage": capture["sha256"]}
            or row.get("source_current_stat") != expected_stat
            or row.get("current_sha256_verified") is not False
            or row.get("historical_content_reverified") is not False
            or row.get("source_shape") != case["capture"]["shape"]
            or row.get("target_shape") != [40, len(case["target_render"]["prefix_ids"]), 2048]
            or row.get("in_memory_probe_positions") != 8
            or row.get("durable_tensor_files") != 0):
        _fail(f"case provenance/geometry changed: {case['case_id']}")
    proof = row.get("native_prefill_proof")
    prefix_ids = case.get("target_render", {}).get("prefix_ids")
    if (not isinstance(proof, dict) or not isinstance(prefix_ids, list)
            or set(proof) != {"consumed_input_ids", "input_ids_sha256", "input_tokens",
                              "resulting_cache_tokens"}
            or proof.get("consumed_input_ids") != prefix_ids
            or proof.get("input_tokens") != len(prefix_ids)
            or proof.get("resulting_cache_tokens") != len(prefix_ids)
            or proof.get("input_ids_sha256") != _trace_digest(prefix_ids)):
        _fail("native recipient prefill proof changed")
    cka = row.get("cka")
    matrix_names = {
        "k", "v", "candidate_joint", "anchored_joint", "k_null", "v_null",
        "anchored_joint_null", "k_null_subtracted", "v_null_subtracted",
        "anchored_joint_null_subtracted",
    }
    if not isinstance(cka, dict) or set(cka.get("matrices", {})) != matrix_names:
        _fail("case CKA evidence changed")
    for kind in matrix_names:
        _matrix(cka["matrices"][kind], 36, 40, f"case {kind} CKA")
    diagnostics = cka.get("diagnostics")
    diagnostic_names = {"k", "v", "candidate_joint", "anchored_joint",
                        "k_null", "v_null", "anchored_joint_null"}
    if not isinstance(diagnostics, dict) or set(diagnostics) != diagnostic_names:
        _fail("case CKA diagnostics changed")
    for name in diagnostic_names:
        if not isinstance(diagnostics[name], dict) or diagnostics[name].get("scores") != cka["matrices"][name]:
            _fail("case CKA diagnostic/matrix binding changed")
    for name in ("k", "v", "anchored_joint"):
        expected = [[None if base is None or null is None else base - null
                     for base, null in zip(base_row, null_row)]
                    for base_row, null_row in zip(cka["matrices"][name],
                                                  cka["matrices"][name + "_null"])]
        if cka["matrices"][name + "_null_subtracted"] != expected:
            _fail("case CKA null subtraction changed")
    _finite(row, f"case {case['case_id']}")


def _mean_cka(case_rows: list[Mapping[str, Any]], kind: str,
              mask: list[bool]) -> list[list[float]]:
    result: list[list[float]] = []
    for source in range(36):
        values = []
        for target in range(40):
            cells = [row["cka"]["matrices"][kind][source][target] for row in case_rows]
            if not mask[target]:
                values.append(0.0)
            elif any(cell is None for cell in cells):
                _fail("informative descriptive CKA cell is undefined")
            else:
                values.append(sum(float(cell) for cell in cells) / len(cells))
        result.append(values)
    return result


def _validate_outer(result: Mapping[str, Any], outer: Mapping[str, Any],
                    frozen: Mapping[str, Any]) -> None:
    probe = outer.get("probe")
    if result.get("outer_probe") != probe or not isinstance(probe, dict):
        _fail("result does not exactly bind outer probe")
    if (probe.get("documents") != 64 or probe.get("samples_per_document") != 8
            or probe.get("unsupported_outer_variation") is not False
            or result.get("channel_policy") != frozen.get("channel_policy")):
        _fail("outer sample/support policy changed")
    masks = frozen["channel_policy"]["fit_channel_defined"]
    mappings = frozen["mappings"]
    comparisons = result.get("comparisons")
    if not isinstance(comparisons, dict) or set(comparisons) != set(mappings):
        _fail("comparison mapping inventory changed")
    for kind in ("k", "v"):
        if probe.get("fit_channel_defined", {}).get(kind) != masks[kind]:
            _fail("outer support mask differs from frozen support")
        documents = probe.get(f"document_{kind}_r2")
        if not isinstance(documents, list) or len(documents) != 64:
            _fail("outer document inventory changed")
        for index, document in enumerate(documents):
            _matrix(document, 36, 40, f"outer document {kind}[{index}]")
            for source in range(36):
                for target, defined in enumerate(masks[kind]):
                    if (defined and document[source][target] is None) or (
                            not defined and document[source][target] is not None):
                        _fail("outer document score does not match frozen support mask")
        for name, mapping_value in mappings.items():
            comparison = comparisons[name]
            if comparison.get("mapping") != mapping_value:
                _fail("result mapping differs from frozen mapping")
            mapping = mapping_value["source_by_target"]
            section = comparison.get(kind, {})
            informative = [index for index, value in enumerate(masks[kind]) if value]
            if section.get("informative_target_layers") != informative:
                _fail("comparison support summary changed")
            expected = [sum(document[mapping[target]][target] for target in informative)
                        / len(informative) for document in documents] if informative else []
            depth = [sum(document[BASELINE[target]][target] for target in informative)
                     / len(informative) for document in documents] if informative else []
            deltas = [selected - baseline for selected, baseline in zip(expected, depth)]
            if section.get("paired_document_deltas") != deltas:
                _fail("outer 64-document comparison summary changed")
            if section.get("paired_document_bootstrap") != _bootstrap(deltas):
                _fail("outer paired bootstrap changed")
            selected_per_layer = [
                sum(document[mapping[target]][target] for document in documents) / 64
                if masks[kind][target] else None for target in range(40)]
            depth_per_layer = [
                sum(document[BASELINE[target]][target] for document in documents) / 64
                if masks[kind][target] else None for target in range(40)]
            improved = 0
            for target in informative:
                selected_value = selected_per_layer[target]
                depth_value = depth_per_layer[target]
                if selected_value is None or depth_value is None:
                    _fail("informative per-layer summary is null")
                improved += selected_value > depth_value
            if (section.get("mapped_per_layer_r2") != selected_per_layer
                    or section.get("depth_per_layer_r2") != depth_per_layer
                    or section.get("layers_improved") != improved):
                _fail("outer per-layer summary changed")
            mean_key = "mapped_mean_r2"
            if informative and (section.get(mean_key) != sum(expected) / 64
                                or section.get("depth_mean_r2") != sum(depth) / 64
                                or section.get("delta") != sum(deltas) / 64):
                _fail("outer aggregate comparison changed")
            anchors = probe.get(f"anchor_{kind}_r2")
            if not isinstance(anchors, list) or len(anchors) != 40:
                _fail("outer anchor summary geometry changed")
            anchor_mean = (sum(anchors[target] for target in informative) / len(informative)
                           if informative else None)
            if (section.get("anchor_mean_r2") != anchor_mean
                    or section.get("mapped_minus_anchor_r2") != (
                        section["mapped_mean_r2"] - anchor_mean if informative else None)):
                _fail("outer anchor comparison changed")
            for metric_name in ("squared_error", "max_absolute_error"):
                errors = probe.get(f"{kind}_{metric_name}")
                _matrix(errors, 36, 40, f"outer {kind} {metric_name}", nullable=False)
                if not isinstance(errors, list):
                    _fail("outer prediction-error matrix changed")
                if (section.get(f"mapped_{metric_name}_by_layer") != [
                        errors[mapping[target]][target] for target in range(40)]
                        or section.get(f"depth_{metric_name}_by_layer") != [
                            errors[BASELINE[target]][target] for target in range(40)]):
                    _fail("outer prediction-error summary changed")


def _bootstrap(deltas: list[float]) -> dict[str, Any]:
    import numpy as np

    values = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(2026100117)
    indices = rng.integers(0, len(values), size=(10_000, len(values)))
    means = values[indices].mean(axis=1, dtype=np.float64)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {"documents": len(deltas), "bootstrap_samples": 10_000, "confidence": 0.95,
            "seed": 2026100117, "mean": float(values.mean(dtype=np.float64)),
            "lower": float(lower), "upper": float(upper), "paired_by_document": True}


def _validate_cka_comparisons(result: Mapping[str, Any], frozen: Mapping[str, Any],
                              case_rows: list[Mapping[str, Any]]) -> None:
    masks = frozen["channel_policy"]["fit_channel_defined"]
    for name, mapping_value in frozen["mappings"].items():
        mapping = mapping_value["source_by_target"]
        comparison = result["comparisons"][name]
        for kind in ("k", "v"):
            section = comparison.get(kind + "_cka")
            if not isinstance(section, dict) or section.get("statistic") != "CKA":
                _fail("CKA comparison section changed")
            mask = masks[kind]
            informative = [target for target, defined in enumerate(mask) if defined]
            documents = [row["cka"]["matrices"][kind] for row in case_rows]
            selected = [sum(document[mapping[target]][target] for target in informative)
                        / len(informative) for document in documents] if informative else []
            depth = [sum(document[BASELINE[target]][target] for target in informative)
                     / len(informative) for document in documents] if informative else []
            deltas = [left - right for left, right in zip(selected, depth)]
            selected_layers = [sum(document[mapping[target]][target] for document in documents) / 64
                               if mask[target] else None for target in range(40)]
            depth_layers = [sum(document[BASELINE[target]][target] for document in documents) / 64
                            if mask[target] else None for target in range(40)]
            improved = 0
            for target in informative:
                selected_value = selected_layers[target]
                depth_value = depth_layers[target]
                if selected_value is None or depth_value is None:
                    _fail("informative CKA layer is null")
                improved += selected_value > depth_value
            expected = {
                "informative_target_layers": informative,
                "undefined_target_layers": [target for target in range(40) if not mask[target]],
                "mapped_mean_cka": sum(selected) / 64 if informative else None,
                "depth_mean_cka": sum(depth) / 64 if informative else None,
                "delta": sum(deltas) / 64 if informative else None,
                "layers_improved": improved,
                "mapped_per_layer_cka": selected_layers,
                "depth_per_layer_cka": depth_layers,
                "paired_document_deltas": deltas,
                "paired_document_bootstrap": _bootstrap(deltas) if deltas else None,
                "statistic": "CKA",
            }
            if section != expected:
                _fail("validation CKA comparison summary changed")


def _descriptive_mean(case_rows: list[Mapping[str, Any]], kind: str) -> dict[str, Any]:
    scores, counts = [], []
    for source in range(36):
        score_row, count_row = [], []
        for target in range(40):
            cells = [row["cka"]["matrices"][kind][source][target] for row in case_rows]
            defined = [cell for cell in cells if cell is not None]
            count_row.append(len(defined))
            score_row.append(sum(defined) / len(cells) if len(defined) == len(cells) else None)
        scores.append(score_row)
        counts.append(count_row)
    return {"scores": scores, "defined_document_counts": counts, "documents": len(case_rows)}


def _validate_precision(value: Any) -> None:
    if not isinstance(value, dict):
        _fail("precision evidence is missing")
    rows = value.get("implicated_coefficients")
    expected = [(layer, channel) for layer in (20, 23, 24, 26, 27, 29)
                for channel in ("q", "k")]
    if (value.get("requested_load_dtype") != "torch.bfloat16"
            or value.get("execution_dtype") != "torch.float32"
            or value.get("all_implicated_values_preserved_exactly") is not True
            or type(value.get("parameter_tensors")) is not int
            or value["parameter_tensors"] <= 0
            or not isinstance(rows, list) or len(rows) != 12):
        _fail("BF16-load/FP32 precision evidence changed")
    for row, identity in zip(rows, expected):
        if (not isinstance(row, dict) or (row.get("layer"), row.get("channel")) != identity
                or row.get("load_dtype") != "torch.bfloat16"
                or row.get("execution_dtype") != "torch.float32"
                or type(row.get("load_nonzero")) is not int or row["load_nonzero"] <= 0
                or type(row.get("execution_nonzero")) is not int or row["execution_nonzero"] <= 0
                or row.get("exact_load_value_preservation") is not True
                or row.get("load_sha256") != row.get("roundtrip_sha256")
                or not isinstance(row.get("load_sha256"), str) or len(row["load_sha256"]) != 64):
            _fail("implicated Q/K precision evidence changed")


def validate_diagnostic(
    protocol: Mapping[str, Any],
    edge: Mapping[str, Any],
    files: Mapping[str, bytes],
    physical_closure: Mapping[str, Any],
) -> dict[str, Any]:
    """Decode and validate one complete metadata-only diagnostic response."""

    cases = _validate_protocol(protocol, edge)
    if physical_closure.get("schema") != "direct-layer-physical-closure/v1":
        _fail("physical closure schema changed")
    _false_flags(physical_closure, "physical closure")
    bindings = physical_closure.get("metadata_files")
    if not isinstance(bindings, dict) or set(bindings) != set(files):
        _fail("physical closure file inventory differs from retrieved files")
    for name, raw in files.items():
        if not isinstance(raw, bytes):
            _fail("retrieved files must be raw bytes")
        binding = bindings[name]
        if (not isinstance(binding, dict) or binding.get("bytes") != len(raw)
                or binding.get("sha256") != _sha(raw)):
            _fail(f"physical binding changed: {name}")
        if name.endswith((".pt", ".pth", ".bin", ".safetensors", ".npy", ".npz")):
            _fail("tensor output was retrieved")
        if name.endswith(".json"):
            decoded = _json(raw, name)
            present = [flag for flag in FLAGS if flag in decoded]
            if present and (len(present) != len(FLAGS)
                            or any(decoded[flag] is not False for flag in FLAGS)):
                _fail(f"{name} certification flags changed")
    if (not isinstance(physical_closure.get("protocol_sha256"), str)
            or len(physical_closure["protocol_sha256"]) != 64
            or physical_closure.get("historical_tensor_hashes") != 0
            or physical_closure.get("new_tensor_files") != 0
            or physical_closure.get("new_tensor_bytes") != 0
            or physical_closure.get("tensor_files") != []
            or physical_closure.get("gpu_owners") != []):
        _fail("physical zero-output/exit contract changed")
    exit_row = physical_closure.get("exit")
    if (not isinstance(exit_row, dict) or exit_row.get("returncode") != 0
            or exit_row.get("timed_out") is not False
            or exit_row.get("child_reaped") is not True):
        _fail("GPU child was not cleanly exited and reaped")
    pids = physical_closure.get("owned_pids_absent")
    if not isinstance(pids, list) or len(pids) != 2 or any(type(pid) is not int for pid in pids):
        _fail("owned processes were not proven reaped")
    lock = physical_closure.get("lock")
    configured_lock = protocol.get("lock", {})
    if (not isinstance(lock, dict) or lock.get("path") != configured_lock.get("path")
            or lock.get("device") != configured_lock.get("device")
            or lock.get("inode") != configured_lock.get("inode") or lock.get("free") is not True):
        _fail("original lock identity/free proof changed")
    source_stats = physical_closure.get("source_current_stats")
    expected_stats = [case["source_current_stat"] for case in cases]
    if source_stats != expected_stats:
        _fail("physical source-stat closure differs from frozen cases")

    prefix = "run-v1/"
    required = {prefix + name for name in (
        "RUN.json", "admission.json", "progress.jsonl", "model-before.json",
        "model-after.json", "precision-load.json", "inner-probe.json",
        "FROZEN-MAPPINGS.json", "recipient-release.json", "outer-probe.json",
        "result.json", "cleanup.json", "DONE.json",
    )}
    required.update(prefix + case["case_id"] + ".json" for case in cases)
    attempt_files = {"dispatch.json", "monitor-launch.json", "monitor.log",
                     "launch.json", "exit.json", "run.log"}
    if set(files) != required | attempt_files or prefix + "FAILED.json" in files:
        _fail("complete success metadata is missing or FAILED exists")
    json_files = {name: _json(files[name], name) for name in required if name.endswith(".json")}
    flagged = {
        "RUN.json", "precision-load.json", "inner-probe.json", "FROZEN-MAPPINGS.json",
        "outer-probe.json", "result.json", "DONE.json",
    }
    flagged.update(case["case_id"] + ".json" for case in cases)
    for name in flagged:
        _false_flags(json_files[prefix + name], prefix + name)

    run = json_files[prefix + "RUN.json"]
    pid = run.get("pid")
    if (type(pid) is not int or pid <= 0
            or run.get("protocol_sha256") != physical_closure["protocol_sha256"]
            or run.get("ordered_cases_sha256") != _canonical(cases)):
        _fail("RUN bindings changed")
    gpu_total, admission_unix = _validate_resource(
        json_files[prefix + "admission.json"], protocol, pid, admission=True)
    dispatch = _json(files["dispatch.json"], "dispatch.json")
    monitor_launch = _json(files["monitor-launch.json"], "monitor-launch.json")
    launch = _json(files["launch.json"], "launch.json")
    exit_file = _json(files["exit.json"], "exit.json")
    monitor_pid = launch.get("monitor_pid")
    if (type(monitor_pid) is not int or monitor_pid <= 0 or monitor_pid == pid
            or launch.get("pid") != pid
            or launch.get("config_sha256") != physical_closure["protocol_sha256"]
            or launch.get("timeout_seconds") != 900
            or dispatch.get("schema") != "qwen-granite-layer-diagnostic-dispatch/v1"
            or dispatch.get("monitor_pid") != monitor_pid
            or dispatch.get("config_sha256") != physical_closure["protocol_sha256"]
            or dispatch.get("output") != protocol.get("output")
            or monitor_launch.get("schema") != "qwen-granite-layer-diagnostic-monitor-launch/v1"
            or any(monitor_launch.get(key) != dispatch.get(key)
                   for key in ("monitor_pid", "unix", "config_sha256", "output"))
            or exit_file != physical_closure["exit"]
            or any(exit_file.get(key) != launch.get(key) for key in launch)
            or exit_file.get("signals_received") != []
            or exit_file.get("signals_sent") != []
            or set(physical_closure["owned_pids_absent"]) != {pid, monitor_pid}):
        _fail("attempt lifecycle/identity crosslinks changed")
    chronology = [dispatch.get("unix"), launch.get("started_unix"), run.get("unix"),
                  json_files[prefix + "DONE.json"].get("unix"), exit_file.get("finished_unix"),
                  physical_closure.get("checked_unix")]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in chronology):
        _fail("attempt lifecycle chronology changed")
    numeric_chronology = [float(cast(int | float, value)) for value in chronology]
    if numeric_chronology != sorted(numeric_chronology):
        _fail("attempt lifecycle chronology changed")
    progress_rows = []
    for line in files[prefix + "progress.jsonl"].splitlines():
        progress_rows.append(_json(line, "progress row"))
    if not progress_rows or progress_rows[0].get("stage") != "loading_native_recipient":
        _fail("progress stage sequence changed")
    resource_times = [admission_unix]
    for row in progress_rows:
        if row.get("stage") == "native_cache_capture":
            total, resource_unix = _validate_resource(
                row.get("resources"), protocol, pid, admission=False)
            if total != gpu_total or resource_unix > row.get("unix", -math.inf):
                _fail("runtime GPU total/timestamp changed")
            resource_times.append(resource_unix)
    frozen = json_files[prefix + "FROZEN-MAPPINGS.json"]
    first_validation = next((row["unix"] for row in progress_rows
                             if row.get("stage") == "native_cache_capture"
                             and row.get("phase") == "validation"), None)
    if first_validation is None or frozen.get("unix", math.inf) > first_validation:
        _fail("mapping was not frozen before outer capture")
    captures = [row for row in progress_rows if row.get("stage") == "native_cache_capture"]
    if ([row.get("phase") for row in captures] != ["discovery"] * 64 + ["validation"] * 64
            or [row.get("completed") for row in captures] != list(range(1, 65)) * 2
            or any(row.get("total") != 64 for row in captures)):
        _fail("capture progress does not prove exact 64/64 phases")
    done_unix = json_files[prefix + "DONE.json"].get("unix")
    if (not isinstance(done_unix, (int, float)) or isinstance(done_unix, bool)
            or resource_times != sorted(resource_times)
            or resource_times[0] < run["unix"] or resource_times[-1] > done_unix):
        _fail("resource timestamps do not fit RUN/DONE chronology")
    stages = [row.get("stage") for row in progress_rows]
    if (stages.count("inner_layer_probe") != 1
            or stages.count("outer_layer_probe_refit") != 1
            or stages.index("inner_layer_probe") >= stages.index("native_cache_capture", 65)
            or stages.index("outer_layer_probe_refit") <= stages.index("native_cache_capture", 65)
            or next(row for row in progress_rows if row.get("stage") == "inner_layer_probe").get(
                "candidate_pairs") != 1440):
        _fail("inner/outer probe progress stages changed")

    case_rows = []
    for case in cases:
        row = json_files[prefix + case["case_id"] + ".json"]
        _validate_case(row, case, edge)
        case_rows.append(row)

    inner_wrapper = json_files[prefix + "inner-probe.json"]
    inner = inner_wrapper.get("probe")
    if not isinstance(inner, dict) or frozen.get("inner_probe") != inner:
        _fail("frozen inner probe binding changed")
    scores = _selection_scores(inner)
    policy = frozen.get("selection_score_policy")
    if (not isinstance(policy, dict) or policy.get("scores") != scores
            or policy.get("weighting") != "fixed_equal_k_v_constant_channel_zero_term"
            or policy.get("target_layers") != 40):
        _fail("v2 equal-weight selection score policy changed")
    masks = inner["fit_channel_defined"]
    for kind in ("k", "v"):
        informative = [target for target, defined in enumerate(masks[kind]) if defined]
        means = [(sum(inner[f"{kind}_r2"][source][target]
                      - inner[f"anchor_{kind}_r2"][target] for target in informative)
                  / len(informative) if informative else None) for source in range(36)]
        if (policy.get(f"informative_{kind}_layers") != len(informative)
                or policy.get(f"informative_{kind}_mean_delta_by_source") != means):
            _fail("v2 selection score summary changed")
    if (frozen.get("depth_baseline") != BASELINE
            or frozen.get("selection_case_ids") != [case["case_id"] for case in cases[32:64]]
            or frozen.get("validation_not_read") is not True):
        _fail("mapping freeze cohort/baseline changed")
    mappings = frozen.get("mappings", {})
    expected_strategies = {
        "primary_monotone": "monotone_maximum_sum",
        "independent": "independent_argmax",
        "descriptive_cka_monotone": "monotone_maximum_sum",
        "descriptive_cka_independent": "independent_argmax",
    }
    if set(mappings) != set(expected_strategies):
        _fail("frozen mapping inventory changed")
    primary = _map_object(mappings["primary_monotone"], expected_strategies["primary_monotone"], 32,
                          "primary")
    independent = _map_object(mappings["independent"], expected_strategies["independent"], 32,
                              "independent")
    if primary != _monotone(scores) or independent != _independent(scores):
        _fail("score-derived mapping is not the exact v2 mapping")
    selection_rows = case_rows[32:64]
    selection_masks = frozen["channel_policy"]["fit_channel_defined"]
    mean_k = _mean_cka(selection_rows, "k", selection_masks["k"])
    mean_v = _mean_cka(selection_rows, "v", selection_masks["v"])
    descriptive = [[(mean_k[source][target] + mean_v[source][target]) / 2
                    for target in range(40)] for source in range(36)]
    if (_map_object(mappings["descriptive_cka_monotone"], "monotone_maximum_sum", 32,
                    "descriptive monotone") != _monotone(descriptive)
            or _map_object(mappings["descriptive_cka_independent"], "independent_argmax", 32,
                           "descriptive independent") != _independent(descriptive)):
        _fail("descriptive CKA mapping changed")

    before = json_files[prefix + "model-before.json"]
    after = json_files[prefix + "model-after.json"]
    if before != after or before.get("finite") is not True:
        _fail("recipient model changed or is nonfinite")
    tensors = before.get("tensors")
    if (not isinstance(tensors, list) or before.get("tensor_count") != len(tensors)
            or any(not isinstance(tensor, dict) or tensor.get("finite") is not True
                   or tensor.get("dtype") != "torch.float32" for tensor in tensors)):
        _fail("recipient tensor manifest is not finite FP32")
    _finite(before, "recipient model manifest")
    precision = json_files[prefix + "precision-load.json"]
    if (precision.get("checkpoint_load_dtype") != "torch.bfloat16"
            or precision.get("execution_dtype") != "torch.float32"
            or not precision.get("load_precision_evidence")):
        _fail("BF16-load/FP32-execution proof changed")
    _validate_precision(precision["load_precision_evidence"])
    for name in ("recipient-release.json", "cleanup.json"):
        cleanup = json_files[prefix + name]
        if (cleanup.get("strict_zero") is not True
                or cleanup.get("allocated_bytes") != 0
                or cleanup.get("reserved_bytes") != 0):
            _fail("strict-zero cleanup failed")

    result = json_files[prefix + "result.json"]
    outer = json_files[prefix + "outer-probe.json"]
    if (result.get("schema") != "qwen-granite-layer-correspondence-result/v1"
            or result.get("edge") != EDGE or result.get("primary") != "primary_monotone"
            or result.get("baseline") != {"source_by_target": BASELINE, "strategy": "normalized_depth",
                                          "source_layers": 36, "target_layers": 40,
                                          "train_documents": 0}
            or result.get("frozen_mappings_sha256") != _sha(files[prefix + "FROZEN-MAPPINGS.json"])
            or result.get("execution_domain") != "BF16 checkpoint load then FP32 eager execution"
            or result.get("load_precision_evidence") != precision["load_precision_evidence"]
            or result.get("historical_source_files_opened") != 128
            or result.get("historical_source_files_rehashed") != 0
            or result.get("durable_tensor_files") != 0
            or result.get("native_recipient_tensor_files") != 0):
        _fail("result identity/precision/tensor policy changed")
    _validate_outer(result, outer, frozen)
    validation_rows = case_rows[64:]
    _validate_cka_comparisons(result, frozen, validation_rows)
    expected_cka = {name: _descriptive_mean(validation_rows, name)
                    for name in case_rows[0]["cka"]["matrices"]}
    if result.get("validation_cka_mean_matrices") != expected_cka:
        _fail("validation descriptive CKA summary changed")
    _finite(result, "result")
    done = json_files[prefix + "DONE.json"]
    if done.get("result_sha256") != _sha(files[prefix + "result.json"]):
        _fail("DONE does not bind result")
    return {
        "validated": True,
        "edge": EDGE,
        "cases": 128,
        "fit": 32,
        "selection": 32,
        "outer": 64,
        "source_layers": 36,
        "target_layers": 40,
        "metadata_files": len(files),
        "tensor_outputs": 0,
        "historical_tensor_hashes": 0,
    }


# Collector-facing name.  Keep the descriptive spelling above for direct users.
validate = validate_diagnostic
