"""Fail-closed, descriptive-only comparison of the completed ablation DEV rows."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Mapping, Sequence

SCHEMA = "natural-objective-ablation-descriptive-comparison/v1"
PROTOCOL_SCHEMA = "natural-objective-ablation-descriptive-evaluation-protocol/v1"
CANDIDATES = ("starting_checkpoint", "unchanged_objective", "kl_cache_ablation")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
BUCKETS = ("approximately-256", "approximately-512")
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
OLD_VALIDATOR_SHA256 = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
KNOWN_BINDINGS = {
    "original_protocol": (8585, "42825802ad9bf54b7319ec4c20f4f7f478a624997f15ecabbf2201e669760a48"),
    "data": (75972820, "f7a744de252e87a65faac3ef5b0cd6a22d3aa633b687eaf322e4b93d877aebc2"),
    "manifest": (11981, "a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3"),
    "captures": (3994891, "946a17500aa02550ab99a46da1393c62b9708f9db7b1453787421588a082e54c"),
    "endpoints_frozen": (1093, "903cf5a638e18c0e13d5f4eb6faf49247ac88cded2d399c950a073aa1a13b198"),
    "source_parameter_before": (123101, "b66e591cbb4ab80b462d01118b6a0cfb019c9f06a79576ab6f025c40260e9479"),
    "source_parameter_after": (123101, "b66e591cbb4ab80b462d01118b6a0cfb019c9f06a79576ab6f025c40260e9479"),
    "failure_acceptance": (6314, "5edce7d2d32dd958f3687fc8a7dfc07bc910cbd7212b35624dcec0ca88a51898"),
}
CHECKPOINTS = {
    "starting_checkpoint": (392225017, "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"),
    "unchanged_objective": (392225017, "5843ccaf3dc9dec77960d483b014619070c8e37524a59e961e18a195862b7f84"),
    "kl_cache_ablation": (392225017, "db9b3839ea1d494dee23c7ca31bd08041f86cb058fdb275141543d579b55c524"),
}
HERE = Path(__file__).resolve().parent


class ComparisonError(ValueError):
    """Retrieved evidence is incomplete or internally inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha(path)}


def _json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSON file: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSON: {path}") from error


def _jsonl(path: Path) -> list[dict[str, Any]]:
    value = _json_lines(path)
    if any(not isinstance(row, dict) for row in value):
        raise ComparisonError(f"JSONL rows must be objects: {path}")
    return value


def _json_lines(path: Path) -> list[Any]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSONL file: {path}")
    try:
        return [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSONL: {path}") from error


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError(f"{label} is nonfinite")
    return float(value)


def _bound(record: Any, local: Path, label: str) -> dict[str, Any]:
    if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
            or record.get("bytes") != local.stat().st_size or record.get("sha256") != sha(local)):
        raise ComparisonError(f"{label} binding changed")
    return record


def _remote_binding(record: Any, local: Path, remote: Path, label: str) -> None:
    if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
            or record.get("path") != str(remote)
            or record.get("bytes") != local.stat().st_size or record.get("sha256") != sha(local)):
        raise ComparisonError(f"{label} retrieved binding changed")


def _load_validator() -> Any:
    path = HERE.parent.parent / "native-relative-transfer-v1" / "compare_results.py"
    if sha(path) != OLD_VALIDATOR_SHA256:
        raise ComparisonError("frozen transfer row validator changed")
    name = "descriptive_frozen_transfer_validator"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load frozen transfer row validator")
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


def _parity(row: Mapping[str, Any]) -> dict[str, Any]:
    try:
        parity = row["arms"]["native_cached"]["parity"]
    except (KeyError, TypeError) as error:
        raise ComparisonError("native parity evidence is missing") from error
    required = {"maximum_abs_logit_delta", "exact_argmax", "maximum_abs_nll_delta", "kl",
                "passed", "original_strict_gate_passed"}
    if not isinstance(parity, dict) or set(parity) != required:
        raise ComparisonError("native parity evidence changed")
    logit = _finite(parity["maximum_abs_logit_delta"], "parity logit delta")
    nll = abs(_finite(parity["maximum_abs_nll_delta"], "parity NLL delta"))
    kl = abs(_finite(parity["kl"], "parity KL"))
    exact = parity["exact_argmax"]
    if not isinstance(exact, bool) or logit < 0:
        raise ComparisonError("native parity fields changed")
    passed = nll <= PARITY["nll_tolerance"] and kl <= PARITY["kl_tolerance"] and exact
    if parity["passed"] is not passed or parity["original_strict_gate_passed"] is not passed:
        raise ComparisonError("native parity arithmetic changed")
    return {"passed": passed, "exact_argmax": exact, "maximum_abs_logit_delta": logit,
            "maximum_abs_nll_delta": nll, "kl": kl}


def _validate_row_relaxed(validator: Any, row: dict[str, Any], case: dict[str, Any],
                          captures: dict[str, Any], wrong: dict[str, dict[str, Any]]) -> dict[str, Any]:
    parity = _parity(row)
    clone = dict(row)
    clone["arms"] = dict(row["arms"])
    cached = dict(row["arms"]["native_cached"])
    cached_parity = dict(cached["parity"])
    cached_parity.update({"passed": True, "exact_argmax": True})
    cached["parity"] = cached_parity
    clone["arms"]["native_cached"] = cached
    parsed = validator._validate_row(clone, case, "phi3", "gh200", captures, wrong)
    parsed["parity"] = parity
    return parsed


def _manifest(path: Path, label: str) -> dict[str, Any]:
    value = _json(path)
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest is nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    canonical = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                          allow_nan=False).encode()).hexdigest()
    if observed != canonical:
        raise ComparisonError(f"{label} manifest digest changed")
    return value


def _default_control(value: Any, candidate: str) -> None:
    if (not isinstance(value, dict) or value.get("control") != "frozen_untrained_mapper"
            or value.get("seed") != 2026093004
            or value.get("adapter_class") != "PositionAwareAdapter"
            or value.get("dimensions") != {"source_layers": 36, "source_width": 2048,
                "target_layers": 32, "target_width": 6144, "rank": 256,
                "residual_rank": 64}
            or value.get("dtype") != "float32"
            or value.get("endpoint_parameters_copied") is not False
            or value.get("buffer_values_equal") is not True
            or value.get("buffer_storage_aliased") is not False
            or value.get("parameter_storage_aliased") is not False
            or value.get("training") is not False
            or value.get("all_parameters_frozen") is not True
            or value.get("position_feature_schema") != "mesh-alignment-geometry/v1"
            or value.get("position_feature_width") != 8
            or value.get("copied_buffers") != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
            or value.get("normalization_buffers") != ["x_mean", "x_scale", "y_mean", "y_scale"]
            or value.get("parameter_initialization") != "adapter_class_default_initialization"
            or value.get("parameter_names") != ["bias", "decoder", "encoder",
                "film_scale_bias", "film_scale_weight", "film_shift_bias",
                "film_shift_weight", "residual_down", "residual_up"]
            or not isinstance(value.get("normalization_sha256"), str)
            or len(value["normalization_sha256"]) != 64):
        raise ComparisonError(f"{candidate} default control changed")


def _candidate_rows(run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any],
                    captures: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_validator()
    cases = [case for case in payload["cases"] if case["study_split"] == "validation"]
    wrong = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    parsed: dict[str, list[dict[str, Any]]] = {}
    evidence: dict[str, Any] = {}
    for candidate in CANDIDATES:
        root = run / "evaluation" / candidate
        raw = _jsonl(root / "measurements.jsonl")
        checkpoint = protocol["checkpoints"][candidate]
        if (len(raw) != 64 or [row.get("case_id") for row in raw] != [case["id"] for case in cases]
                or any(row.get("candidate") != candidate for row in raw)
                or any(row.get("checkpoint_sha256") != checkpoint["sha256"] for row in raw)
                or any(row.get("optimizer_updates") != 0 or row.get("descriptive_only") is not True
                       or row.get("qualification_allowed") is not False
                       or row.get("quality_certified") is not False
                       or row.get("promotion_allowed") is not False for row in raw)):
            raise ComparisonError(f"{candidate} inventory or descriptive flags changed")
        parsed[candidate] = [_validate_row_relaxed(validator, row, case, captures, wrong)
                             for row, case in zip(raw, cases, strict=True)]
        before = _json(root / "adapter-before.json")
        after = _json(root / "adapter-after.json")
        if before != after or not isinstance(before, list) or len(before) != 2:
            raise ComparisonError(f"{candidate} adapters changed during evaluation")
        for index, value in enumerate(before):
            if not isinstance(value, dict) or value.get("finite") is not True:
                raise ComparisonError(f"{candidate} adapter {index} is nonfinite")
        control = _json(root / "default-weight-control.json")
        _default_control(control, candidate)
        evidence[candidate] = {"measurements": binding(root / "measurements.jsonl"),
            "adapter_before": binding(root / "adapter-before.json"),
            "adapter_after": binding(root / "adapter-after.json"),
            "default_weight_control": binding(root / "default-weight-control.json"),
            "candidate_manifest_sha256": before[0].get("manifest_sha256")}
    for candidate in CANDIDATES[1:]:
        for baseline, row in zip(parsed["starting_checkpoint"], parsed[candidate], strict=True):
            if (baseline["case_id"] != row["case_id"] or baseline["target_ids"] != row["target_ids"]
                    or baseline["native_argmax"] != row["native_argmax"]
                    or baseline["native_logits_sha256"] != row["native_logits_sha256"]
                    or abs(baseline["native_nll"] - row["native_nll"]) > PARITY["nll_tolerance"]):
                raise ComparisonError("native full-prefix reference changed between candidates")
    return parsed, evidence


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    if set(rows) != set(CANDIDATES) or any(len(rows[name]) != 64 for name in CANDIDATES):
        raise ComparisonError("descriptive summary requires three exact 64-row candidates")
    result: dict[str, Any] = {}
    for candidate in CANDIDATES:
        buckets: dict[str, Any] = {}
        for bucket in BUCKETS:
            selected = [row for row in rows[candidate] if row["bucket"] == bucket]
            if len(selected) != 32:
                raise ComparisonError("descriptive bucket inventory changed")
            mapped = [row["arms"]["mapped_correct_source"] for row in selected]
            controls: dict[str, Any] = {}
            for control in CONTROLS:
                values = [row["arms"][control] for row in selected]
                controls[control] = {
                    "mean_nll_advantage_over_mapped": fmean(row["nll_delta"] for row in values)
                        - fmean(row["nll_delta"] for row in mapped),
                    "mean_kl_advantage_over_mapped": fmean(row["kl"] for row in values)
                        - fmean(row["kl"] for row in mapped),
                    "mapped_strictly_better_count": sum(
                        m["nll_delta"] < c["nll_delta"] and m["kl"] < c["kl"]
                        for m, c in zip(mapped, values, strict=True)),
                }
            parity = [row["parity"] for row in selected]
            buckets[bucket] = {
                "mean_mapped_nll_delta": fmean(row["nll_delta"] for row in mapped),
                "mean_mapped_native_kl": fmean(row["kl"] for row in mapped),
                "control_advantages": controls,
                "mapped_strictly_better_than_all_controls_count": sum(
                    all(mapped[index]["nll_delta"] < row["arms"][control]["nll_delta"]
                        and mapped[index]["kl"] < row["arms"][control]["kl"]
                        for control in CONTROLS) for index, row in enumerate(selected)),
                "original_strict_parity_gate_passed": all(item["passed"] for item in parity),
                "original_strict_parity_failure_count": sum(not item["passed"] for item in parity),
                "maximum_abs_nll_delta": max(item["maximum_abs_nll_delta"] for item in parity),
                "maximum_abs_kl": max(item["kl"] for item in parity),
                "maximum_abs_logit_delta": max(item["maximum_abs_logit_delta"] for item in parity),
            }
        result[candidate] = buckets
    paired: dict[str, Any] = {}
    for left, right in (("unchanged_objective", "starting_checkpoint"),
                        ("kl_cache_ablation", "starting_checkpoint"),
                        ("kl_cache_ablation", "unchanged_objective")):
        key = f"{left}_minus_{right}"
        paired[key] = {}
        for bucket in BUCKETS:
            left_rows = [row for row in rows[left] if row["bucket"] == bucket]
            right_rows = [row for row in rows[right] if row["bucket"] == bucket]
            paired[key][bucket] = {
                "mean_mapped_nll_delta_difference": fmean(
                    left_row["arms"]["mapped_correct_source"]["nll_delta"]
                    - right_row["arms"]["mapped_correct_source"]["nll_delta"]
                    for left_row, right_row in zip(left_rows, right_rows, strict=True)),
                "mean_mapped_native_kl_difference": fmean(
                    left_row["arms"]["mapped_correct_source"]["kl"]
                    - right_row["arms"]["mapped_correct_source"]["kl"]
                    for left_row, right_row in zip(left_rows, right_rows, strict=True)),
            }
    return {"candidates": result, "paired_differences": paired,
            "winner_selected": False, "qualification_evaluated": False,
            "descriptive_only": True}


def compare(run: Path, protocol_path: Path, protocol_sha256: str) -> dict[str, Any]:
    if sha(protocol_path) != protocol_sha256:
        raise ComparisonError("protocol changed")
    protocol = _json(protocol_path)
    required_protocol = {"schema", "seed", "case_count", "scored_tokens", "candidates", "arms",
        "timeout_seconds", "parity", "cuda", "lock", "runtime_versions", "output_root", "code",
        "original_protocol", "original_driver", "data", "manifest", "captures", "checkpoints",
        "endpoints_frozen", "source_parameter_before", "source_parameter_after", "failure_acceptance",
        "cohort_exposed", "training_authorized", "descriptive_only", "qualification_allowed",
        "quality_certified", "promotion_allowed"}
    if (set(protocol) != required_protocol
            or protocol.get("schema") != PROTOCOL_SCHEMA or protocol.get("seed") != 2026100105
            or protocol.get("case_count") != 64 or protocol.get("scored_tokens") != 64
            or protocol.get("candidates") != list(CANDIDATES)
            or protocol.get("parity") != PARITY or protocol.get("descriptive_only") is not True
            or protocol.get("training_authorized") is not False
            or protocol.get("qualification_allowed") is not False
            or protocol.get("quality_certified") is not False
            or protocol.get("promotion_allowed") is not False):
        raise ComparisonError("descriptive protocol changed")
    code = protocol.get("code")
    local_comparator = binding(Path(__file__))
    if (not isinstance(code, dict) or set(code) != {"driver", "descriptive_base", "comparator"}
            or code["comparator"].get("bytes") != local_comparator["bytes"]
            or code["comparator"].get("sha256") != local_comparator["sha256"]):
        raise ComparisonError("descriptive code closure changed")
    for name, (size, digest) in KNOWN_BINDINGS.items():
        record = protocol.get(name)
        if not isinstance(record, dict) or record.get("bytes") != size or record.get("sha256") != digest:
            raise ComparisonError(f"{name} frozen binding changed")
    for name, (size, digest) in CHECKPOINTS.items():
        record = protocol.get("checkpoints", {}).get(name)
        if not isinstance(record, dict) or record.get("bytes") != size or record.get("sha256") != digest:
            raise ComparisonError(f"{name} checkpoint changed")
    if not run.is_dir() or (run / "FAILED.json").exists() or (run / "cleanup-error.json").exists():
        raise ComparisonError("descriptive run is absent or failed")
    result_path = run / "result.json"
    result = _json(result_path)
    work = _json(run / "WORK-COMPLETE.json")
    if (result.get("schema") != "natural-objective-ablation-descriptive-evaluation-result/v1"
            or result.get("cases_per_candidate") != 64
            or result.get("candidates") != list(CANDIDATES)
            or result.get("source_captures_verified") != 576
            or result.get("cohort_exposed") is not True
            or result.get("descriptive_only") is not True
            or result.get("qualification_allowed") is not False
            or result.get("training_performed") is not False
            or result.get("quality_certified") is not False
            or result.get("promotion_allowed") is not False
            or result.get("protocol_sha256") != protocol_sha256
            or set(work) != {"result", "protocol_sha256", "strict_zero_cleanup",
                "descriptive_only", "qualification_allowed", "quality_certified", "promotion_allowed"}
            or work.get("protocol_sha256") != protocol_sha256
            or work.get("strict_zero_cleanup") is not True
            or work.get("descriptive_only") is not True
            or work.get("qualification_allowed") is not False
            or work.get("quality_certified") is not False
            or work.get("promotion_allowed") is not False):
        raise ComparisonError("descriptive result lifecycle changed")
    remote_run = Path(protocol["output_root"]) / "run-v1"
    _remote_binding(work["result"], result_path, remote_run / "result.json", "result")
    cleanup = _json(run / "cleanup.json")
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ComparisonError("descriptive cleanup is not strict zero")
    before = _manifest(run / "model-before.json", "model before")
    after = _manifest(run / "model-after.json", "model after")
    if before != after or result.get("model_manifest_sha256") != before.get("manifest_sha256"):
        raise ComparisonError("frozen Phi model changed")
    data_path = Path(protocol["data"]["path"])
    captures_path = Path(protocol["captures"]["path"])
    # Retrieved comparisons may rewrite remote paths to local immutable copies.
    if not data_path.is_file():
        data_path = HERE.parent / "cases-v1.json"
    if not captures_path.is_file():
        captures_path = HERE.parent / "retrieved-v1/gh200/run-v1/source/captures.json"
    _bound(protocol["data"], data_path, "data")
    _bound(protocol["captures"], captures_path, "captures")
    payload = _json(data_path)
    captures = _json(captures_path)
    rows, evidence = _candidate_rows(run, protocol, payload, captures)
    failures = {name: [row["case_id"] for row in rows[name] if not row["parity"]["passed"]]
                for name in CANDIDATES}
    if (result.get("parity_failures") != failures
            or result.get("original_strict_parity_gate_passed") is not (not any(failures.values()))):
        raise ComparisonError("original strict parity failure inventory changed")
    for candidate in CANDIDATES:
        record = result.get("results", {}).get(candidate)
        local = run / "evaluation" / candidate / "measurements.jsonl"
        if (not isinstance(record, dict) or record.get("rows") != 64
                or record.get("checkpoint") != protocol["checkpoints"][candidate]
                or record.get("candidate_manifest_sha256")
                != evidence[candidate]["candidate_manifest_sha256"]
                or record.get("original_strict_parity_gate_passed") is not (not failures[candidate])
                or record.get("original_strict_parity_failure_case_ids") != failures[candidate]):
            raise ComparisonError(f"{candidate} result binding changed")
        _remote_binding(record["measurements"], local,
                        remote_run / "evaluation" / candidate / "measurements.jsonl",
                        f"{candidate} measurements")
    return {"schema": SCHEMA, "protocol": binding(protocol_path), "run": str(run.resolve()),
        "result": binding(result_path), "evidence": evidence, "summary": summarize(rows),
        "original_parity_gate": PARITY,
        "original_strict_parity_gate_passed": not any(failures.values()),
        "original_strict_parity_failure_case_ids": failures,
        "original_execution_failed": True, "cohort_exposed": True,
        "internal_validation_retired": True, "descriptive_only": True,
        "qualification_evaluated": False, "qualification_allowed": False,
        "winner_selected": False, "quality_certified": False,
        "route_qualified": False, "promotion_allowed": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ComparisonError("comparison output must be exclusive")
    value = compare(args.run, args.protocol, args.protocol_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
