"""Fail-closed evidence replay for the selected-layer comparison study."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Mapping, Sequence

SCHEMA = "qwen-phi-selected-layer-comparison/v1"
PROTOCOL_SCHEMA = "qwen-phi-selected-layer-comparison-protocol/v1"
RESULT_SCHEMA = "qwen-phi-selected-layer-comparison-result/v1"
CANDIDATES = ("normalized_depth", "primary_monotone")
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
VALIDATOR_SHA = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
HERE = Path(__file__).resolve().parent
NON_QUALIFYING = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "winner_selected": False,
    "promotion_allowed": False,
}
GATES = {
    "minimum_mean_kl_gain": 0.10,
    "minimum_paired_kl_improvements": 20,
    "maximum_mean_nll_degradation": 0.05,
    "maximum_large_nll_degradations": 8,
    "large_nll_degradation_threshold": 0.10,
    "minimum_cases_beating_all_controls": 20,
    "required_native_parity_passes": 32,
}
ABSOLUTE_REFERENCES = {
    "maximum_mean_mapped_nll_delta": 0.02,
    "maximum_mean_native_kl": 0.02,
}


class ComparisonError(ValueError):
    """Execution evidence is missing or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }


def _json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSON file: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSON: {path}") from error


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSONL file: {path}")
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSONL: {path}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ComparisonError("JSONL row changed")
    return rows


def _finite(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ComparisonError(f"{label} is nonfinite")
    return float(value)


def _valid_barrier(value: Any) -> bool:
    if (
        not isinstance(value, dict)
        or value.get("sequence")
        != ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"]
        or set(value)
        != {
            "sequence",
            "before",
            "after",
            "observed_peak_allocated",
            "observed_peak_reserved",
        }
    ):
        return False
    for phase in ("before", "after"):
        row = value.get(phase)
        if (
            not isinstance(row, dict)
            or set(row) != {"allocated", "reserved"}
            or any(
                isinstance(item, bool) or not isinstance(item, int) or item < 0
                for item in row.values()
            )
            or row["reserved"] < row["allocated"]
        ):
            return False
    return (
        value["after"]["allocated"] <= value["before"]["allocated"]
        and value["after"]["reserved"] <= value["before"]["reserved"]
    )


def _resources(value: Any, protocol: Mapping[str, Any], run_pid: int) -> None:
    if not isinstance(value, dict):
        raise ComparisonError("resource observation changed")
    cuda = protocol["cuda"]
    gpu, host, processes = (
        value.get("gpu"),
        value.get("host_memory"),
        value.get("processes"),
    )
    if (
        not isinstance(gpu, dict)
        or gpu.get("uuid") != cuda["gpu_uuid"]
        or not isinstance(host, dict)
        or not isinstance(processes, list)
        or _finite(value.get("unix"), "resource timestamp") <= 0
        or not isinstance(value.get("own_bytes"), int)
        or value["own_bytes"] < 0
        or value["own_bytes"] > cuda["process_ceiling_bytes"]
        or not isinstance(value.get("free_disk_bytes"), int)
        or value["free_disk_bytes"] < cuda["disk_reserve_bytes"]
        or host.get("process_rss_bytes", cuda["process_rss_ceiling_bytes"] + 1)
        > cuda["process_rss_ceiling_bytes"]
    ):
        raise ComparisonError("resource limits changed")
    allowed = {cuda["protected_pid"], run_pid}
    if any(
        not isinstance(row, dict)
        or row.get("pid") not in allowed
        or not isinstance(row.get("used_bytes"), int)
        or row["used_bytes"] < 0
        for row in processes
    ):
        raise ComparisonError("foreign GPU process observed")


def _local_binding(record: Any, path: Path, label: str) -> None:
    if (
        not isinstance(record, dict)
        or set(record) != {"path", "bytes", "sha256"}
        or record.get("bytes") != path.stat().st_size
        or record.get("sha256") != sha(path)
    ):
        raise ComparisonError(f"{label} binding changed")


def _bound(record: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(record, dict)
        or set(record) != {"path", "bytes", "sha256"}
        or not isinstance(record.get("path"), str)
        or not record["path"]
        or isinstance(record.get("bytes"), bool)
        or not isinstance(record.get("bytes"), int)
        or record["bytes"] <= 0
        or not isinstance(record.get("sha256"), str)
        or len(record["sha256"]) != 64
    ):
        raise ComparisonError(f"{label} binding changed")
    return record


def _staged(protocol_path: Path, filename: str) -> Path:
    candidate = protocol_path.parent / "upload-v1" / filename
    return candidate if candidate.is_file() else protocol_path.parent / filename


def _manifest(path: Path, label: str) -> dict[str, Any]:
    value = _json(path)
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    if observed != canonical(body):
        raise ComparisonError(f"{label} manifest digest changed")
    return value


def _manifest_value(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (
        observed != canonical(body)
        or not isinstance(tensors, list)
        or not tensors
        or value.get("tensor_count") != len(tensors)
        or any(
            not isinstance(row, dict) or row.get("finite") is not True
            for row in tensors
        )
    ):
        raise ComparisonError(f"{label} manifest changed")
    return value


def _control(root: Path, expected_manifest_sha256: str) -> dict[str, Any]:
    before = _json(root / "adapter-before.json")
    after = _json(root / "adapter-after.json")
    if before != after or not isinstance(before, list) or len(before) != 2:
        raise ComparisonError(
            "candidate/default manifests changed during TRAIN evaluation"
        )
    for index, manifest in enumerate(before):
        _manifest_value(manifest, f"evaluation adapter {index}")
    if before[0]["manifest_sha256"] != expected_manifest_sha256:
        raise ComparisonError("evaluation candidate differs from frozen checkpoint")
    control = _json(root / "default-weight-control.json")
    if (
        control.get("control") != "frozen_untrained_mapper"
        or control.get("seed") != 2026093004
        or control.get("adapter_class") != "PositionAwareAdapter"
        or control.get("dimensions")
        != {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 32,
            "target_width": 6144,
            "rank": 256,
            "residual_rank": 64,
        }
        or control.get("dtype") != "float32"
        or control.get("endpoint_parameters_copied") is not False
        or control.get("buffer_values_equal") is not True
        or control.get("buffer_storage_aliased") is not False
        or control.get("parameter_storage_aliased") is not False
        or control.get("training") is not False
        or control.get("all_parameters_frozen") is not True
        or control.get("position_feature_schema") != "mesh-alignment-geometry/v1"
        or control.get("position_feature_width") != 8
        or control.get("copied_buffers")
        != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
        or control.get("normalization_buffers")
        != ["x_mean", "x_scale", "y_mean", "y_scale"]
        or control.get("parameter_initialization")
        != "adapter_class_default_initialization"
        or control.get("parameter_names")
        != [
            "bias",
            "decoder",
            "encoder",
            "film_scale_bias",
            "film_scale_weight",
            "film_shift_bias",
            "film_shift_weight",
            "residual_down",
            "residual_up",
        ]
        or not isinstance(control.get("normalization_sha256"), str)
        or len(control["normalization_sha256"]) != 64
    ):
        raise ComparisonError("default control construction changed")
    return {
        "measurements": binding(root / "measurements.jsonl"),
        "adapter_before": binding(root / "adapter-before.json"),
        "adapter_after": binding(root / "adapter-after.json"),
        "default_control": binding(root / "default-weight-control.json"),
        "candidate_manifest_sha256": before[0]["manifest_sha256"],
    }


def _load_validator() -> Any:
    colocated = HERE / "frozen_measurement_validator.py"
    path = (
        colocated
        if colocated.is_file()
        else HERE.parent / "native-relative-transfer-v1/compare_results.py"
    )
    if sha(path) != VALIDATOR_SHA:
        raise ComparisonError("frozen measurement validator changed")
    spec = importlib.util.spec_from_file_location(
        "fit_frozen_measurement_validator", path
    )
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load measurement validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parity(row: Mapping[str, Any]) -> dict[str, Any]:
    value = row.get("arms", {}).get("native_cached", {}).get("parity")
    required = {
        "maximum_abs_logit_delta",
        "exact_argmax",
        "maximum_abs_nll_delta",
        "kl",
        "passed",
        "original_strict_gate_passed",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ComparisonError("native parity evidence changed")
    nll = abs(_finite(value["maximum_abs_nll_delta"], "parity NLL"))
    kl = abs(_finite(value["kl"], "parity KL"))
    logit = _finite(value["maximum_abs_logit_delta"], "parity logit")
    exact = value["exact_argmax"]
    if not isinstance(exact, bool) or logit < 0:
        raise ComparisonError("native parity fields changed")
    passed = exact and nll <= 1e-4 and kl <= 1e-5
    if (
        value["passed"] is not passed
        or value["original_strict_gate_passed"] is not passed
    ):
        raise ComparisonError("native parity arithmetic changed")
    return {
        "passed": passed,
        "exact_argmax": exact,
        "maximum_abs_nll_delta": nll,
        "kl": kl,
        "maximum_abs_logit_delta": logit,
    }


def _parsed_row(
    validator: Any,
    row: dict[str, Any],
    case: dict[str, Any],
    captures: dict[str, Any],
    wrong: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    parity = _parity(row)
    clone = dict(row)
    clone["arms"] = dict(row["arms"])
    cached = dict(clone["arms"]["native_cached"])
    cached["parity"] = {**cached["parity"], "passed": True, "exact_argmax": True}
    clone["arms"]["native_cached"] = cached
    parsed = validator._validate_row(clone, case, "phi3", "gh200", captures, wrong)
    parsed["parity"] = parity
    return parsed


def _nonqualifying(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in NON_QUALIFYING.items()):
        raise ComparisonError(f"{label} publication flags changed")


def _protocol(value: Any, path: Path, payload: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != PROTOCOL_SCHEMA:
        raise ComparisonError("protocol schema changed")
    _nonqualifying(value, "protocol")
    expected = {
        "worker_id": "gh200",
        "seed": 2026100111,
        "case_count": 2112,
        "train_cases": 2048,
        "dev_cases": 64,
        "initialization_cases": 16,
        "updates_per_arm": 2048,
        "training_arms": list(CANDIDATES),
        "evaluation_candidates": list(CANDIDATES),
        "measurement_arms": [
            "native_cached", "mapped_correct_source", "physical_source_zero",
            "shuffled_source", "frozen_untrained_mapper",
        ],
        "source_alias": "qwen3",
        "target_alias": "phi3",
        "source_load_dtype": "float16",
        "target_load_dtype": "float16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "scored_tokens": 64,
        "initialization": {"seed": 2026100112, "ridge": 0.01, "maximum_tokens": 16384},
        "optimizer": {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                      "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0},
        "objective": "pure_kl",
        "checkpoint_steps": [2048],
        "endpoint_step": 2048,
        "evaluation_before_endpoints_frozen": False,
        "training_authorized": True,
        "parity": PARITY,
        "comparison_gates": GATES,
        "absolute_references": ABSOLUTE_REFERENCES,
    }
    if any(value.get(key) != wanted for key, wanted in expected.items()):
        raise ComparisonError("protocol scientific contract changed")
    mappings = value.get("mappings")
    if (
        not isinstance(mappings, dict)
        or set(mappings) != set(CANDIDATES)
        or mappings["normalized_depth"]
        != [0,1,2,3,5,6,7,8,9,10,11,12,14,15,16,17,18,19,20,21,23,24,25,26,27,28,29,30,32,33,34,35]
        or mappings["primary_monotone"]
        != [1,1,2,2,7,7,8,8,9,9,9,22,22,22,22,23,
            23,23,23,26,26,27,27,27,30,30,30,30,30,35,35,35]
    ):
        raise ComparisonError("frozen layer mappings changed")
    bindings = (
        "manifest", "data", "data_readiness", "plan", "training_capture_index",
        "layer_audit_result", "frozen_mappings", "layer_audit_acceptance",
        "data_independent_readiness", "native_domain_reference", "postprocessor",
    )
    for key in bindings:
        _bound(value.get(key), key)
    local_data = (
        path.parent / "upload-v1/cases-v1.json"
        if (path.parent / "upload-v1/cases-v1.json").is_file()
        else path.parent / "cases-v1.json"
    )
    _local_binding(value["data"], local_data, "data")
    independent_path = _staged(path, "data-independent-readiness-v1.json")
    native_path = _staged(path, "native-domain-reference-v1.json")
    _local_binding(
        value["data_independent_readiness"], independent_path, "data-independent readiness"
    )
    _local_binding(value["native_domain_reference"], native_path, "native domain")
    _local_binding(value["postprocessor"], Path(__file__).resolve(), "postprocessor")
    independent = _json(independent_path)
    native = _json(native_path)
    _nonqualifying(independent, "data-independent readiness")
    _nonqualifying(native, "native-domain reference")
    readiness = _json(_staged(path, "data-readiness-v1.json"))
    acceptance = _json(_staged(path, "layer-audit-acceptance.json"))
    _nonqualifying(readiness, "data readiness")
    _nonqualifying(acceptance, "layer-audit acceptance")
    independent_bindings = independent.get("bindings")
    expected_independent_bindings = {
        "cases": value["data"],
        "data_readiness": value["data_readiness"],
        "plan": value["plan"],
        "prepare_data": value["code"]["prepare"],
        "training_captures": value["training_capture_index"],
        "layer_audit_acceptance": value["layer_audit_acceptance"],
        "native_domain_reference": value["native_domain_reference"],
        "exclusions": binding(_staged(path, "exclusions-v1.json")),
        "initializer_cohort_description": binding(
            _staged(path, "initializer-cohort-description-v1.json")
        ),
    }
    if not isinstance(independent_bindings, dict) or set(independent_bindings) != set(
        expected_independent_bindings
    ):
        raise ComparisonError("independent data evidence bindings changed")
    for key, expected_binding in expected_independent_bindings.items():
        observed = independent_bindings[key]
        if (
            not isinstance(observed, dict)
            or observed.get("sha256") != expected_binding.get("sha256")
            or observed.get("bytes") != expected_binding.get("bytes")
        ):
            raise ComparisonError(f"independent data {key} binding changed")
    manifest = native.get("model_manifest", {})
    manifest_body = dict(manifest) if isinstance(manifest, dict) else {}
    manifest_digest = manifest_body.pop("manifest_sha256", None)
    tensors = manifest.get("tensors") if isinstance(manifest, dict) else None
    if (
        readiness.get("schema") != "qwen-phi-selected-layer-data-readiness/v1"
        or readiness.get("training_order_unchanged") is not True
        or readiness.get("selection_outcome_blind") is not True
        or readiness.get("training_performed") is not False
        or readiness.get("training_capture_tensors_transferred") is not False
        or independent.get("schema")
        != "qwen-phi-selected-layer-comparison-data-independent-readiness/v1"
        or independent.get("verdict") != "APPROVE_PROSPECTIVE_DATA_AND_NATIVE_DOMAIN"
        or independent.get("selection_outcome_blind") is not True
        or independent.get("training_performed") is not False
        or acceptance.get("schema")
        != "layer-audit-gh200-admission-retry-independent-acceptance/v1"
        or acceptance.get("verdict") != "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT"
        or acceptance.get("bindings", {}).get("result", {}).get("sha256")
        != value["layer_audit_result"]["sha256"]
        or acceptance.get("bindings", {}).get("frozen_mappings", {}).get("sha256")
        != value["frozen_mappings"]["sha256"]
        or native.get("schema") != "qwen-phi-selected-layer-native-domain-reference/v1"
        or native.get("domain") != "fp16_load_fp32_execution"
        or manifest.get("finite") is not True
        or manifest.get("tensor_count") != 195
        or manifest_digest != canonical(manifest_body)
        or not isinstance(tensors, list)
        or len(tensors) != 195
        or any(
            row.get("finite") is not True
            or row.get("dtype") != "torch.float32"
            or row.get("device") != "cuda"
            for row in tensors
        )
        or manifest.get("manifest_sha256")
        != "a4c0d9a9b633fe53489ca04a47654f945001d8db91546afd25143c560e6d7b64"
        or native.get("source_audit_model_before", {}).get("sha256")
        != acceptance.get("bindings", {}).get("model_before", {}).get("sha256")
    ):
        raise ComparisonError("independent data or native-domain evidence changed")
    if (
        payload.get("seed") != 2026100111
        or payload.get("runtime_seed") != 2026100111
        or payload.get("initialization_seed") != 2026100112
        or value.get("initialization_case_ids_sha256")
        != canonical(payload["initialization_ids"])
        or value.get("training_schedule_sha256") != canonical(_schedule(payload))
        or value.get("evaluation_case_ids_sha256") != canonical(payload["validation_ids"])
    ):
        raise ComparisonError("protocol data digests changed")
    return value


def _native_manifest(protocol_path: Path) -> dict[str, Any]:
    value = _json(_staged(protocol_path, "native-domain-reference-v1.json"))
    return _manifest_value(value.get("model_manifest"), "native-domain model")


def _schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("training_schedule")
    if (
        not isinstance(rows, list)
        or len(rows) != 2048
        or rows != payload.get("training_order")
        or any(
            set(row) != {"step", "block", "case_id"}
            or row.get("step") != index
            or row.get("block") != (index - 1) // 128 + 1
            for index, row in enumerate(rows, 1)
        )
        or len({row["case_id"] for row in rows}) != 2048
    ):
        raise ComparisonError("one-pass TRAIN schedule changed")
    return [
        {"continuation_step": row["step"], "cumulative_step": row["step"],
         "epoch": 1, "case_id": row["case_id"]}
        for row in rows
    ]


def _capture_index(
    run: Path, protocol_path: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    local = (
        protocol_path.parent / "upload-v1/training-captures-v1.json"
        if (protocol_path.parent / "upload-v1/training-captures-v1.json").is_file()
        else protocol_path.parent / "training-captures-v1.json"
    )
    _local_binding(protocol["training_capture_index"], local, "training captures")
    reused = _json(local)
    fresh = _json(run / "source/captures.json")
    if not isinstance(reused, dict) or not isinstance(fresh, dict):
        raise ComparisonError("capture index changed")
    captures = {**reused, **fresh}
    ids = [case["id"] for case in payload["cases"]]
    if (
        set(reused) != set(payload["training_ids"])
        or set(fresh) != set(payload["validation_ids"])
        or set(captures) != set(ids)
        or len(captures) != 2112
    ):
        raise ComparisonError("reused/fresh capture partition changed")
    return captures


def _initialization(
    root: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any],
    captures: Mapping[str, Any], label: str,
) -> dict[str, Any]:
    report = _json(root / "initialization-report.json")
    _nonqualifying(report, f"{label} initialization")
    mapping = protocol["mappings"][label]
    if (
        report.get("arm") != label
        or report.get("seed") != 2026100112
        or report.get("initialization_case_ids") != payload["initialization_ids"]
        or report.get("initialization_case_ids_sha256")
        != canonical(payload["initialization_ids"])
        or report.get("mapping") != mapping
        or report.get("mapping_sha256") != canonical(mapping)
        or report.get("evidence_rows") != 32
    ):
        raise ComparisonError("fresh initialization identity changed")
    domain = report.get("load_precision_evidence")
    if domain != {"domain": "fp16_load_fp32_execution"}:
        raise ComparisonError("observed FP16-load FP32 execution proof changed")
    evidence = _jsonl(root / "initialization-layers.jsonl")
    evidence_path = root / "initialization-layers.jsonl"
    if len(evidence) != 32 or report.get("evidence_sha256") != sha(evidence_path):
        raise ComparisonError("initializer layer inventory changed")
    proof = report.get("proof")
    proof_keys = {
        "schema", "case_ids", "cases", "training_only", "seed", "dimensions",
        "parameters", "ridge", "maximum_tokens", "pairs", "reports",
        "runtime_io_performed", "quality_certified", "promotion_allowed",
    }
    pairs = proof.get("pairs") if isinstance(proof, dict) else None
    reports = proof.get("reports") if isinstance(proof, dict) else None
    cases = {case["id"]: case for case in payload["cases"]}
    inputs = _json(root / "initialization-inputs.json")
    _nonqualifying(inputs, f"{label} initialization inputs")
    input_rows = inputs.get("rows") if isinstance(inputs, dict) else None
    declarations = inputs.get("declarations") if isinstance(inputs, dict) else None
    if (
        set(inputs) != {
            "arm", "rows", "declarations", "initialization_case_ids_sha256",
            *NON_QUALIFYING,
        }
        or inputs.get("arm") != label
        or inputs.get("initialization_case_ids_sha256")
        != canonical(payload["initialization_ids"])
        or not isinstance(input_rows, list) or len(input_rows) != 16
        or not isinstance(declarations, list) or len(declarations) != 16
    ):
        raise ComparisonError("initialization input receipt changed")
    digest_keys = {
        "article_sha256", "source_capture_sha256", "source_tensor_sha256",
        "source_render_sha256", "target_render_sha256",
    }
    if (
        not isinstance(proof, dict)
        or set(proof) != proof_keys
        or proof.get("schema") != "qwen-phi-fresh-adapter-initialization/v1"
        or proof.get("case_ids") != payload["initialization_ids"]
        or proof.get("cases") != 16
        or proof.get("training_only") is not True
        or proof.get("seed") != 2026100112
        or proof.get("dimensions") != {
            "source_layers": 36, "source_width": 2048, "target_layers": 32,
            "target_width": 6144, "rank": 256, "residual_rank": 64,
        }
        or proof.get("parameters") != 97_337_344
        or proof.get("ridge") != 0.01
        or proof.get("maximum_tokens") != 16_384
        or proof.get("runtime_io_performed") is not False
        or proof.get("quality_certified") is not False
        or proof.get("promotion_allowed") is not False
        or not isinstance(pairs, list) or len(pairs) != 16
        or not isinstance(reports, list) or len(reports) != 32
    ):
        raise ComparisonError("fresh initialization proof changed")
    pair_keys = {
        "case_id", "article_sha256", "source_capture_sha256",
        "source_tensor_sha256", "source_render_sha256", "target_render_sha256",
        "source_tokens", "target_tokens", "alignment_edges",
    }
    input_keys = {
        "case_id", "article_sha256", "source_capture_sha256",
        "source_tensor_sha256", "source_render_sha256", "target_render_sha256",
        "study_split", "source_geometry", "target_geometry", "source_prefix_ids",
        "target_prefix_ids", "target_native_prefix_proof",
    }
    declaration_keys = pair_keys - {"source_tokens", "target_tokens", "alignment_edges"}
    for case_id, pair, input_row, declaration in zip(
        payload["initialization_ids"], pairs, input_rows, declarations, strict=True
    ):
        case, capture = cases[case_id], captures[case_id]
        source_ids = input_row.get("source_prefix_ids") if isinstance(input_row, dict) else None
        target_ids = input_row.get("target_prefix_ids") if isinstance(input_row, dict) else None
        source_summary = case["render_checks"]["qwen3"]["prefix_ids"]
        target_summary = case["render_checks"]["phi3"]["prefix_ids"]
        declared = {key: input_row.get(key) for key in declaration_keys}
        if (
            not isinstance(pair, dict) or set(pair) != pair_keys
            or pair.get("case_id") != case_id
            or pair.get("article_sha256") != case["article_sha256"]
            or pair.get("source_capture_sha256") != capture["file"]["sha256"]
            or pair.get("source_tokens") != case["render_checks"]["qwen3"]["prefix_tokens"]
            or pair.get("target_tokens") != case["render_checks"]["phi3"]["prefix_tokens"]
            or isinstance(pair.get("alignment_edges"), bool)
            or not isinstance(pair.get("alignment_edges"), int)
            or pair["alignment_edges"] < max(pair["source_tokens"], pair["target_tokens"])
            or any(not isinstance(pair.get(key), str) or len(pair[key]) != 64
                   or any(char not in "0123456789abcdef" for char in pair[key])
                   for key in digest_keys)
            or not isinstance(input_row, dict) or set(input_row) != input_keys
            or not isinstance(declaration, dict) or set(declaration) != declaration_keys
            or declaration != declared
            or any(pair.get(key) != declaration.get(key) for key in declaration_keys)
            or input_row.get("study_split") != "training"
            or not isinstance(source_ids, list) or not isinstance(target_ids, list)
            or source_summary != {"count": len(source_ids), "sha256": canonical(source_ids)}
            or target_summary != {"count": len(target_ids), "sha256": canonical(target_ids)}
            or capture.get("prefill_proof", {}).get("consumed_input_ids") != source_ids
            or input_row.get("source_render_sha256") != canonical({
                "prefix_ids": source_ids, "geometry": input_row.get("source_geometry")
            })
            or input_row.get("target_render_sha256") != canonical({
                "prefix_ids": target_ids, "geometry": input_row.get("target_geometry")
            })
            or input_row.get("target_native_prefix_proof") != {
                "input_tokens": len(target_ids), "consumed_input_ids": target_ids,
                "input_ids_sha256": canonical([target_ids]),
                "resulting_cache_tokens": len(target_ids),
            }
        ):
            raise ComparisonError("fresh initialization pair proof changed")
    expected_rows = sum(min(1024, pair["target_tokens"]) for pair in pairs)
    for layer, (row, source_layer) in enumerate(zip(evidence, mapping, strict=True)):
        exact_keys = {
            "arm", "mapping_sha256", "layer", "source_layer", "rows", "ridge",
            "ridge_diagonal", "gram_float32_sha256", "rhs_float32_sha256",
            "coefficient_float32_sha256", "backward_error",
            "backward_error_maximum", "postcast_normalized_mse",
            "regularized_training_objective", "zero_coefficient_training_objective",
            "objective_no_worse_than_zero_with_1e_10_tolerance", "finite",
        }
        regularized = _finite(row.get("regularized_training_objective"), "initializer objective")
        zero = _finite(row.get("zero_coefficient_training_objective"), "zero objective")
        mse = _finite(row.get("postcast_normalized_mse"), "initializer postcast MSE")
        if (
            set(row) != exact_keys
            or row.get("arm") != label
            or row.get("layer") != layer
            or row.get("source_layer") != source_layer
            or row.get("mapping_sha256") != canonical(mapping)
            or row.get("rows") != expected_rows
            or row.get("ridge") != 0.01
            or row.get("ridge_diagonal") != 0.01 * expected_rows
            or row.get("finite") is not True
            or row.get("objective_no_worse_than_zero_with_1e_10_tolerance") is not True
            or _finite(row.get("backward_error"), "initializer backward error") > 1e-10
            or row.get("backward_error_maximum") != 1e-10
            or mse < 0 or regularized < 0 or zero < 0
            or regularized > zero + 1e-10 * max(1.0, zero)
            or any(not isinstance(row.get(key), str) or len(row[key]) != 64
                   or any(char not in "0123456789abcdef" for char in row[key])
                   for key in ("gram_float32_sha256", "rhs_float32_sha256",
                               "coefficient_float32_sha256"))
            or reports[layer] != {"layer": layer, "rows": expected_rows,
                                  "normalized_mse": row["postcast_normalized_mse"]}
        ):
            raise ComparisonError("mapped FP64 initializer evidence changed")
    pre = report.get("pre_initialize_parameters")
    post = report.get("post_initialize_parameters")
    if (
        not isinstance(pre, list) or not isinstance(post, list) or not pre
        or [r.get("name") for r in pre] != [r.get("name") for r in post]
        or any(
            not isinstance(row.get("shape"), list)
            or row.get("dtype") != "torch.float32"
            or row.get("requires_grad") is not True
            or not isinstance(row.get("sha256"), str)
            for row in pre + post
        )
    ):
        raise ComparisonError("initializer parameter inventory changed")
    manifest = _manifest_value(report.get("adapter_manifest"), "initialized adapter")
    manifest_rows = {
        row.get("name"): row for row in manifest["tensors"] if isinstance(row, dict)
    }
    if len(manifest_rows) != len(manifest["tensors"]) or any(
        row.get("name") not in manifest_rows
        or manifest_rows[row["name"]].get("shape") != row.get("shape")
        or manifest_rows[row["name"]].get("dtype") != row.get("dtype")
        or manifest_rows[row["name"]].get("native_sha256") != row.get("sha256")
        for row in post
    ):
        raise ComparisonError("initialized parameter evidence differs from adapter manifest")
    return {
        "report": binding(root / "initialization-report.json"),
        "layers": binding(root / "initialization-layers.jsonl"),
        "inputs": binding(root / "initialization-inputs.json"),
        "input_rows": input_rows,
        "pre_initialize_parameters": pre,
        "post_initialize_parameters": post,
        "manifest_sha256": manifest["manifest_sha256"],
    }


def _training(
    run: Path, protocol_path: Path, protocol: Mapping[str, Any],
    payload: Mapping[str, Any], captures: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    schedule = _schedule(payload)
    native_manifest = _native_manifest(protocol_path)
    roster_path = _staged(protocol_path, "roster-manifest-v1.json")
    _local_binding(protocol["manifest"], roster_path, "roster manifest")
    roster = _json(roster_path)
    evidence, endpoints = {}, {}
    for label in CANDIDATES:
        root = run / "recipient/training" / label
        initialization = _initialization(root, protocol, payload, captures, label)
        rows = _jsonl(root / "updates.jsonl")
        if len(rows) != 2048:
            raise ComparisonError("TRAIN update count changed")
        indexed = {case["id"]: case for case in payload["cases"]}
        for expected, row in zip(schedule, rows, strict=True):
            _nonqualifying(row, "TRAIN row")
            case = indexed[expected["case_id"]]
            rendered = case["render_checks"]["phi3"]
            teacher_trace = row.get("teacher_forward_trace")
            mapped_trace = row.get("mapped_forward_trace")
            teacher_proof = row.get("teacher_full_prefix_proof")
            mapped_proof = row.get("mapped_suffix_only_proof")
            row_keys = {
                "continuation_step", "cumulative_step", "epoch", "case_id", "objective",
                "ce", "kl_native_to_mapped", "normalized_prefix_cache_mse", "loss",
                "pre_clip_grad_norm", "clip_norm", "clip_applied", "clip_scale",
                "input_cache_gradient_norm", "input_cache_gradient_tensors",
                "scored_tokens", "target_ids_sha256", "teacher_forward_trace",
                "teacher_full_prefix_proof", "mapped_forward_trace",
                "mapped_suffix_only_proof", "teacher_forward_calls",
                "mapped_forward_calls", "source_mappings", "optimizer_updates",
                "source_frozen", "recipient_frozen", "arm", "source_file",
                *NON_QUALIFYING,
            }
            pre_clip = _finite(row.get("pre_clip_grad_norm"), "TRAIN gradient")
            if (
                set(row) != row_keys
                or {key: row.get(key) for key in expected} != expected
                or row.get("arm") != label
                or row.get("objective") != {
                    "label": "pure_kl", "ce_weight": 0.0, "kl_weight": 1.0,
                    "normalized_prefix_cache_mse_weight": 0.0, "weight_sweep": False,
                }
                or row.get("optimizer_updates") != 1
                or row.get("teacher_forward_calls") != 1
                or row.get("mapped_forward_calls") != 1
                or row.get("source_mappings") != 1
                or row.get("source_frozen") is not True
                or row.get("recipient_frozen") is not True
                or row.get("source_file") != captures[expected["case_id"]]["file"]
                or row.get("scored_tokens") != 64
                or row.get("target_ids_sha256") != rendered["target_ids"]["sha256"]
                or abs(_finite(row.get("loss"), "TRAIN loss")
                       - _finite(row.get("kl_native_to_mapped"), "TRAIN KL")) > 1e-5
                or _finite(row.get("ce"), "TRAIN CE") < 0
                or _finite(row.get("normalized_prefix_cache_mse"), "TRAIN MSE") < 0
                or pre_clip <= 0
                or row.get("clip_norm") != 1.0
                or row.get("clip_applied") is not (pre_clip > 1.0)
                or row.get("clip_scale") != min(1.0, 1.0 / pre_clip)
                or _finite(row.get("input_cache_gradient_norm"), "cache gradient") <= 0
                or row.get("input_cache_gradient_tensors") != 64
                or not isinstance(teacher_trace, list)
                or len(teacher_trace) != 1
                or not isinstance(mapped_trace, list)
                or len(mapped_trace) != 1
                or teacher_trace[0].get("model_id") != "phi3"
                or teacher_trace[0].get("purpose") != "pure_kl_coverage_pure_kl_teacher"
                or teacher_trace[0].get("cache_present") is not False
                or teacher_trace[0].get("input_tokens")
                != rendered["prefix_tokens"] + 64
                or mapped_trace[0].get("model_id") != "phi3"
                or mapped_trace[0].get("purpose") != "pure_kl_coverage_pure_kl_mapped"
                or mapped_trace[0].get("cache_present") is not True
                or mapped_trace[0].get("cache_seq_length") != rendered["prefix_tokens"]
                or mapped_trace[0].get("input_tokens") != 64
                or not isinstance(teacher_proof, dict)
                or teacher_proof.get("execution_kind") != "native_full"
                or teacher_proof.get("target_ids_sha256") != rendered["target_ids"]["sha256"]
                or teacher_proof.get("scored_tokens") != 64
                or not isinstance(mapped_proof, dict)
                or mapped_proof.get("execution_kind") != "cached_suffix"
                or mapped_proof.get("prefix_tokens") != rendered["prefix_tokens"]
                or mapped_proof.get("cache_tokens_consumed") != rendered["prefix_tokens"]
                or mapped_proof.get("target_ids_sha256") != rendered["target_ids"]["sha256"]
                or mapped_proof.get("scored_tokens") != 64
            ):
                raise ComparisonError("TRAIN arithmetic, trace count, or identity changed")
        summary = _json(root / "training-summary.json")
        _nonqualifying(summary, "training summary")
        summary_keys = {
            "objective", "updates", "continuation_epochs", "starting_epoch",
            "cumulative_epochs", "starting_cumulative_step", "cumulative_endpoint_step",
            "cases_per_epoch", "unique_cases", "teacher_forward_calls",
            "mapped_forward_calls", "source_mappings", "optimizer_updates", "first_loss",
            "last_loss", "minimum_pre_clip_grad_norm", "maximum_pre_clip_grad_norm",
            "arm", *NON_QUALIFYING,
        }
        gradients = [_finite(row["pre_clip_grad_norm"], "TRAIN gradient") for row in rows]
        if (
            set(summary) != summary_keys
            or summary.get("arm") != label
            or summary.get("objective") != rows[0]["objective"]
            or summary.get("updates") != 2048
            or summary.get("continuation_epochs") != 1
            or summary.get("starting_epoch") != 0
            or summary.get("cumulative_epochs") != 1
            or summary.get("starting_cumulative_step") != 0
            or summary.get("cumulative_endpoint_step") != 2048
            or summary.get("unique_cases") != 2048
            or summary.get("cases_per_epoch") != 2048
            or any(summary.get(key) != 2048 for key in (
                "optimizer_updates", "teacher_forward_calls", "mapped_forward_calls", "source_mappings"
            ))
            or summary.get("first_loss") != rows[0]["loss"]
            or summary.get("last_loss") != rows[-1]["loss"]
            or summary.get("minimum_pre_clip_grad_norm") != min(gradients)
            or summary.get("maximum_pre_clip_grad_norm") != max(gradients)
        ):
            raise ComparisonError("training summary changed")
        endpoint = _json(root / "endpoint-02048.json")
        _nonqualifying(endpoint, "endpoint")
        checkpoint = _bound(endpoint.get("checkpoint"), "endpoint checkpoint")
        expected_endpoint = {
            "schema": "qwen-phi-selected-layer-adapter/v1",
            "arm": label, "step": 2048,
            "mapping": protocol["mappings"][label],
            "mapping_sha256": canonical(protocol["mappings"][label]),
            "dimensions": protocol["dimensions"], "seed": protocol["seed"],
            "objective": "pure_kl", "optimizer_updates": 2048,
            "training_data_sha256": protocol["data"]["sha256"],
            "training_schedule_sha256": protocol["training_schedule_sha256"],
            "training_capture_index_sha256": protocol["training_capture_index"]["sha256"],
            "source_identity": roster["models"]["qwen3"]["identity"],
            "target_identity": roster["models"]["phi3"]["identity"],
            "target_execution_domain": "fp16_load_fp32_execution",
            "native_domain_manifest_sha256": native_manifest["manifest_sha256"],
            "initialization_seed": 2026100112,
            "initialization_case_ids_sha256": protocol["initialization_case_ids_sha256"],
            **NON_QUALIFYING,
        }
        if (
            set(endpoint) != set(expected_endpoint) | {"checkpoint"}
            or any(endpoint.get(key) != value for key, value in expected_endpoint.items())
        ):
            raise ComparisonError("endpoint lineage changed")
        before = _manifest(root / "adapter-before.json", "adapter before")
        after = _manifest(root / "adapter-after.json", "adapter after")
        if (
            before == after
            or _json(root / "model-before.json") != native_manifest
            or _json(root / "model-after.json") != native_manifest
        ):
            raise ComparisonError("adapter did not change or recipient model changed")
        cleanup = _json(root / "cleanup.json")
        if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
            raise ComparisonError("training cleanup changed")
        endpoints[label] = endpoint
        evidence[label] = {
            "initialization": initialization,
            "updates": binding(root / "updates.jsonl"),
            "summary": binding(root / "training-summary.json"),
            "checkpoint": checkpoint,
            "before_manifest_sha256": before["manifest_sha256"],
            "after_manifest_sha256": after["manifest_sha256"],
        }
    if evidence[CANDIDATES[0]]["initialization"]["pre_initialize_parameters"] != evidence[CANDIDATES[1]]["initialization"]["pre_initialize_parameters"]:
        raise ComparisonError("fresh parameter initialization differs between arms")
    if evidence[CANDIDATES[0]]["initialization"]["input_rows"] != evidence[CANDIDATES[1]]["initialization"]["input_rows"]:
        raise ComparisonError("initialization inputs differ between arms")
    return evidence, endpoints


def _evaluation(
    run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any],
    captures: dict[str, Any], endpoints: Mapping[str, Mapping[str, Any]],
    training: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_validator()
    wrong_rows = payload.get("wrong_source_evidence")
    if not isinstance(wrong_rows, list) or len(wrong_rows) != 64:
        raise ComparisonError("wrong-source evidence inventory changed")
    wrong = {row["case_id"]: row for row in wrong_rows}
    output, evidence = {}, {}
    validation = [case for case in payload["cases"] if case["study_split"] == "validation"]
    for label in CANDIDATES:
        root = run / "recipient/evaluation" / label
        raw = _jsonl(root / "measurements.jsonl")
        if len(raw) != 64 or [row.get("case_id") for row in raw] != payload["validation_ids"]:
            raise ComparisonError("DEV inventory changed")
        for row in raw:
            _nonqualifying(row, "DEV row")
            if (
                row.get("candidate") != label
                or row.get("checkpoint_sha256") != endpoints[label]["checkpoint"]["sha256"]
                or type(row.get("optimizer_updates")) is not int
                or row.get("optimizer_updates") != 0
            ):
                raise ComparisonError("DEV endpoint lineage changed")
        output[label] = [
            _parsed_row(validator, row, case, captures, wrong)
            for row, case in zip(raw, validation, strict=True)
        ]
        evidence[label] = _control(root, training[label]["after_manifest_sha256"])
    for left, right in zip(output[CANDIDATES[0]], output[CANDIDATES[1]], strict=True):
        if (
            left["case_id"] != right["case_id"]
            or left["target_ids"] != right["target_ids"]
            or left["native_logits_sha256"] != right["native_logits_sha256"]
        ):
            raise ComparisonError("native reference changed between candidates")
    return output, evidence


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    buckets, all_pass, kl_pass, nll_pass, harmful_valid = {}, True, True, True, True
    baseline, selected = CANDIDATES
    for bucket in BUCKETS:
        values = {name: [row for row in rows[name] if row["bucket"] == bucket] for name in CANDIDATES}
        before, after = values[baseline], values[selected]
        if len(before) != 32 or len(after) != 32 or [r["case_id"] for r in before] != [r["case_id"] for r in after]:
            raise ComparisonError("paired DEV bucket inventory changed")
        metrics = {
            name: {
                "mean_mapped_native_kl": fmean(_finite(r["arms"]["mapped_correct_source"]["kl"], "KL") for r in items),
                "mean_mapped_nll_delta": fmean(_finite(r["arms"]["mapped_correct_source"]["nll_delta"], "NLL") for r in items),
                "native_parity_passes": sum(r["parity"]["passed"] for r in items),
            }
            for name, items in values.items()
        }
        kl_gains = [
            old["arms"]["mapped_correct_source"]["kl"] - new["arms"]["mapped_correct_source"]["kl"]
            for old, new in zip(before, after, strict=True)
        ]
        nll_degradations = [
            new["arms"]["mapped_correct_source"]["nll_delta"] - old["arms"]["mapped_correct_source"]["nll_delta"]
            for old, new in zip(before, after, strict=True)
        ]
        controls = sum(
            all(
                _finite(row["arms"][control][metric], "control")
                > row["arms"]["mapped_correct_source"][metric]
                for control in CONTROLS for metric in ("kl", "nll_delta")
            ) for row in after
        )
        control_means = {
            control: {
                metric: fmean(
                    _finite(row["arms"][control][metric], f"{control} {metric}")
                    for row in after
                )
                for metric in ("kl", "nll_delta")
            }
            for control in CONTROLS
        }
        selected_means = metrics[selected]
        beats_control_means = all(
            selected_means["mean_mapped_native_kl"] < control_means[control]["kl"]
            and selected_means["mean_mapped_nll_delta"]
            < control_means[control]["nll_delta"]
            for control in CONTROLS
        )
        gates = {
            "mean_kl_gain": fmean(kl_gains) >= 0.10,
            "paired_kl_improvements": sum(value > 0 for value in kl_gains) >= 20,
            "mean_nll_preservation": fmean(nll_degradations) <= 0.05,
            "large_nll_degradations": sum(value > 0.10 for value in nll_degradations) <= 8,
            "beats_all_source_controls": controls >= 20,
            "beats_each_source_control_mean": beats_control_means,
            "native_parity": all(metrics[name]["native_parity_passes"] == 32 for name in CANDIDATES),
        }
        passed = all(gates.values())
        all_pass &= passed
        kl_pass &= gates["mean_kl_gain"] and gates["paired_kl_improvements"]
        nll_pass &= gates["mean_nll_preservation"] and gates["large_nll_degradations"]
        harmful_valid &= (
            gates["mean_kl_gain"]
            and gates["paired_kl_improvements"]
            and gates["beats_all_source_controls"]
            and gates["beats_each_source_control_mean"]
            and gates["native_parity"]
        )
        buckets[bucket] = {
            "candidates": metrics,
            "mean_kl_gain": fmean(kl_gains),
            "paired_kl_improvements": sum(value > 0 for value in kl_gains),
            "mean_nll_degradation": fmean(nll_degradations),
            "large_nll_degradations": sum(value > 0.10 for value in nll_degradations),
            "cases_beating_all_controls": controls,
            "source_control_means": control_means,
            "gates": gates,
            "all_gates_passed": passed,
            "absolute_references_by_candidate": {
                name: {
                    "mean_kl_at_most_0_02": metric["mean_mapped_native_kl"] <= 0.02,
                    "mean_nll_delta_at_most_0_02": metric["mean_mapped_nll_delta"] <= 0.02,
                } for name, metric in metrics.items()
            },
        }
    classification = (
        "SELECTED_LAYER_RECEIVER_QUALITY_SUPPORTED" if all_pass
        else "SELECTED_LAYER_HARMFUL_TRADEOFF" if harmful_valid and kl_pass and not nll_pass
        else "SELECTED_LAYER_RECEIVER_QUALITY_NOT_SUPPORTED"
    )
    return {"classification": classification, "buckets": buckets,
            "absolute_references_descriptive_only": True,
            "representation_probe_separate": True, **NON_QUALIFYING}


def _progress(run: Path, protocol: Mapping[str, Any], freeze_unix: float) -> dict[str, Any]:
    rows = _jsonl(run / "resource-observations.jsonl")
    expected = (
        [("source_capture", None, index) for index in range(1, 65)]
        + sum((
            [("initialization_teacher", None, index) for index in range(1, 17)]
            + [("initialization_solver", label, index) for index in range(1, 33)]
            + [("training", label, index) for index in range(1, 2049)]
            for label in CANDIDATES
        ), [])
        + sum(([("evaluation", label, index) for index in range(1, 65)] for label in CANDIDATES), [])
    )
    if len(rows) != len(expected):
        raise ComparisonError("progress inventory changed")
    run_pid = _json(run / "RUN.json").get("pid")
    for row, (stage, label, completed) in zip(rows, expected, strict=True):
        progress = row.get("progress")
        if (
            not isinstance(progress, dict)
            or progress.get("stage") != stage
            or progress.get("completed") != completed
            or (label is not None and progress.get("arm", progress.get("candidate")) != label)
            or (stage in {"training", "evaluation"}
                and not _valid_barrier(progress.get(
                    "post_update_memory_barrier" if stage == "training" else "post_case_memory_barrier"
                )))
        ):
            raise ComparisonError("ordered progress or memory barrier changed")
        _resources(row.get("resources"), protocol, run_pid)
        timestamp = _finite(row.get("unix"), "progress timestamp")
        if (stage == "evaluation") != (timestamp >= freeze_unix):
            raise ComparisonError("DEV evaluation did not follow endpoint freeze")
    return {"rows": len(rows), "binding": binding(run / "resource-observations.jsonl")}


def _terminal(
    run: Path, result: Mapping[str, Any], recipient: Mapping[str, Any],
    work: Mapping[str, Any], expected_sha256: str, protocol: Mapping[str, Any],
) -> dict[str, Any]:
    recipient_keys = {
        "schema", "models_frozen", "source_files_unchanged", "source_files_after",
        "updates_per_arm", "training_arms", "training_cases",
        "evaluation_candidates", "evaluation_rows", "initialization_cases_per_arm",
        "fresh_optimizer_per_arm", "optimizer_state_resumed", "training_endpoints",
        "results", "representation_probe_is_separate", *NON_QUALIFYING,
    }
    run_record = _json(run / "RUN.json")
    parent = run.parent
    launch = _json(parent / "launch.json")
    monitor_launch = _json(parent / "monitor-launch.json")
    exit_record = _json(parent / "exit.json")
    for label, value in (
        ("RUN", run_record), ("launch", launch),
        ("monitor launch", monitor_launch), ("exit", exit_record),
    ):
        _nonqualifying(value, label)
    pid = run_record.get("pid")
    if isinstance(pid, int) and not isinstance(pid, bool):
        _resources(run_record.get("admission"), protocol, pid)
    if (
        set(recipient) != recipient_keys
        or set(result) != recipient_keys | {"protocol_sha256"}
        or result != {**recipient, "protocol_sha256": expected_sha256}
        or set(work) != {
            "unix", "pid", "protocol_sha256", "result_sha256", *NON_QUALIFYING,
        }
        or work.get("protocol_sha256") != expected_sha256
        or work.get("result_sha256") != sha(run / "result.json")
        or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0
        or work.get("pid") != pid
        or _finite(work.get("unix"), "WORK timestamp") <= 0
        or set(run_record) != {"pid", "unix", "protocol_sha256", "admission", *NON_QUALIFYING}
        or run_record.get("protocol_sha256") != expected_sha256
        or not isinstance(run_record.get("admission"), dict)
        or set(launch) != {"pid", "monitor_pid", "started_unix", *NON_QUALIFYING}
        or launch.get("pid") != pid
        or not isinstance(launch.get("monitor_pid"), int)
        or isinstance(launch.get("monitor_pid"), bool)
        or set(monitor_launch) != {"monitor_pid", "unix", "output", *NON_QUALIFYING}
        or monitor_launch.get("monitor_pid") != launch.get("monitor_pid")
        or Path(str(monitor_launch.get("output"))).name != run.name
        or set(exit_record) != {
            "unix", "returncode", "timed_out", "pid", "signals_received", "error",
            *NON_QUALIFYING,
        }
        or exit_record.get("pid") != pid
        or exit_record.get("returncode") != 0
        or exit_record.get("timed_out") is not False
        or exit_record.get("signals_received") != []
        or exit_record.get("error") is not None
        or _finite(monitor_launch.get("unix"), "monitor launch timestamp") <= 0
        or not (
            0 < _finite(launch.get("started_unix"), "launch timestamp")
            <= _finite(run_record.get("unix"), "RUN timestamp")
            <= _finite(work.get("unix"), "WORK timestamp")
            <= _finite(exit_record.get("unix"), "exit timestamp")
        )
    ):
        raise ComparisonError("terminal result or WORK binding changed")
    return {
        "run": binding(run / "RUN.json"),
        "work_complete": binding(run / "WORK-COMPLETE.json"),
        "monitor_launch": binding(parent / "monitor-launch.json"),
        "launch": binding(parent / "launch.json"),
        "outer_exit": binding(parent / "exit.json"),
    }


def compare(run: Path, protocol_path: Path, expected_sha256: str) -> dict[str, Any]:
    if sha(protocol_path) != expected_sha256:
        raise ComparisonError("protocol SHA changed")
    local_data = (
        protocol_path.parent / "upload-v1/cases-v1.json"
        if (protocol_path.parent / "upload-v1/cases-v1.json").is_file()
        else protocol_path.parent / "cases-v1.json"
    )
    payload = _json(local_data)
    protocol = _protocol(_json(protocol_path), protocol_path, payload)
    for marker in ("FAILED.json", "stage-error.json", "recipient/stage-error.json", "source/stage-error.json"):
        if (run / marker).exists():
            raise ComparisonError(f"run contains failure marker: {marker}")
    result = _json(run / "result.json")
    recipient = _json(run / "recipient/result.json")
    work = _json(run / "WORK-COMPLETE.json")
    for label, value in (("result", result), ("recipient", recipient), ("work", work)):
        _nonqualifying(value, label)
    lifecycle = _terminal(run, result, recipient, work, expected_sha256, protocol)
    if (
        result.get("schema") != RESULT_SCHEMA
        or recipient.get("schema") != RESULT_SCHEMA
        or result.get("protocol_sha256") != expected_sha256
        or result.get("updates_per_arm") != 2048
        or result.get("training_arms") != 2
        or result.get("training_cases") != 2048
        or result.get("evaluation_candidates") != 2
        or result.get("evaluation_rows") != 128
        or result.get("initialization_cases_per_arm") != 16
        or result.get("fresh_optimizer_per_arm") is not True
        or result.get("optimizer_state_resumed") is not False
        or result.get("representation_probe_is_separate") is not True
        or result.get("models_frozen") is not True
        or result.get("source_files_unchanged") is not True
    ):
        raise ComparisonError("terminal result or WORK binding changed")
    captures = _capture_index(run, protocol_path, protocol, payload)
    source_before = _json(run / "recipient/source-files-before.json")
    source_after = _json(run / "recipient/source-files-after.json")
    ordered_ids = [case["id"] for case in payload["cases"]]
    expected_source = {
        "case_ids": ordered_ids,
        "files": [
            {
                "case_id": case_id,
                "article_sha256": captures[case_id]["article_sha256"],
                "file": captures[case_id]["file"],
            }
            for case_id in ordered_ids
        ],
        "source_files_unchanged": True,
        **NON_QUALIFYING,
    }
    if (
        source_before != expected_source
        or source_after != expected_source
        or result.get("source_files_after") != expected_source
    ):
        raise ComparisonError("source files were not proven unchanged")
    training, endpoints = _training(run, protocol_path, protocol, payload, captures)
    frozen = _json(run / "recipient/ENDPOINTS-FROZEN.json")
    _nonqualifying(frozen, "endpoint freeze")
    freeze_unix = _finite(frozen.get("unix"), "endpoint freeze timestamp")
    if (
        frozen.get("endpoints") != endpoints
        or frozen.get("candidates") != endpoints
        or frozen.get("dev_evaluation_observed") is not False
    ):
        raise ComparisonError("endpoint freeze receipt changed")
    rows, evaluation = _evaluation(run, protocol, payload, captures, endpoints, training)
    if recipient.get("training_endpoints") != endpoints or recipient.get("results") != evaluation:
        raise ComparisonError("terminal training or evaluation evidence changed")
    native_manifest = _native_manifest(protocol_path)
    if (
        _json(run / "recipient/parameter-before.json") != native_manifest
        or _json(run / "recipient/parameter-after.json") != native_manifest
    ):
        raise ComparisonError("evaluation model differs from accepted native domain")
    progress = _progress(run, protocol, freeze_unix)
    for cleanup in (run / "source/cleanup.json", run / "recipient/cleanup.json"):
        if _json(cleanup) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
            raise ComparisonError("strict-zero cleanup changed")
    decision = summarize(rows)
    return {
        "schema": SCHEMA,
        "protocol": binding(protocol_path),
        "postprocessor": binding(Path(__file__).resolve()),
        "run_result": binding(run / "result.json"),
        "lifecycle": lifecycle,
        "training": training,
        "evaluation": evaluation,
        "progress": progress,
        "decision": decision,
        **NON_QUALIFYING,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.run, args.protocol, args.protocol_sha256)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"classification": result["decision"]["classification"],
                      "output_sha256": sha(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
