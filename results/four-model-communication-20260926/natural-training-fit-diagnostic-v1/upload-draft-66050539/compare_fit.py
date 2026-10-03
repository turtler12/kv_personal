"""Fail-closed comparison for the fresh-TRAIN three-objective fitting diagnostic."""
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

SCHEMA = "natural-training-fit-diagnostic-comparison/v1"
ARMS = ("ce_kl_cache", "kl_cache", "pure_kl")
CANDIDATES = ("starting_checkpoint", *ARMS)
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
START = {"bytes": 392225017,
         "sha256": "0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37"}
VALIDATOR_SHA = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
HERE = Path(__file__).resolve().parent


class ComparisonError(ValueError):
    """Execution evidence is missing or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                        allow_nan=False).encode()).hexdigest()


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
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError(f"{label} is nonfinite")
    return float(value)


def _local_binding(record: Any, path: Path, label: str) -> None:
    if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
            or record.get("bytes") != path.stat().st_size or record.get("sha256") != sha(path)):
        raise ComparisonError(f"{label} binding changed")


def _bound(record: Any, label: str) -> dict[str, Any]:
    if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
            or not isinstance(record.get("path"), str) or not record["path"]
            or isinstance(record.get("bytes"), bool) or not isinstance(record.get("bytes"), int)
            or record["bytes"] <= 0 or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64):
        raise ComparisonError(f"{label} binding changed")
    return record


def _manifest(path: Path, label: str) -> dict[str, Any]:
    value = _json(path)
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    if observed != canonical(body):
        raise ComparisonError(f"{label} manifest digest changed")
    return value


def _load_validator() -> Any:
    path = HERE.parent / "native-relative-transfer-v1/compare_results.py"
    if sha(path) != VALIDATOR_SHA:
        raise ComparisonError("frozen measurement validator changed")
    spec = importlib.util.spec_from_file_location("fit_frozen_measurement_validator", path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load measurement validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parity(row: Mapping[str, Any]) -> dict[str, Any]:
    value = row.get("arms", {}).get("native_cached", {}).get("parity")
    required = {"maximum_abs_logit_delta", "exact_argmax", "maximum_abs_nll_delta", "kl",
                "passed", "original_strict_gate_passed"}
    if not isinstance(value, dict) or set(value) != required:
        raise ComparisonError("native parity evidence changed")
    nll = abs(_finite(value["maximum_abs_nll_delta"], "parity NLL"))
    kl = abs(_finite(value["kl"], "parity KL"))
    logit = _finite(value["maximum_abs_logit_delta"], "parity logit")
    exact = value["exact_argmax"]
    if not isinstance(exact, bool) or logit < 0:
        raise ComparisonError("native parity fields changed")
    passed = exact and nll <= 1e-4 and kl <= 1e-5
    if value["passed"] is not passed or value["original_strict_gate_passed"] is not passed:
        raise ComparisonError("native parity arithmetic changed")
    return {"passed": passed, "exact_argmax": exact, "maximum_abs_nll_delta": nll,
            "kl": kl, "maximum_abs_logit_delta": logit}


def _parsed_row(validator: Any, row: dict[str, Any], case: dict[str, Any],
                captures: dict[str, Any], wrong: dict[str, dict[str, Any]]) -> dict[str, Any]:
    parity = _parity(row)
    clone = dict(row)
    clone["arms"] = dict(row["arms"])
    cached = dict(clone["arms"]["native_cached"])
    cached["parity"] = {**cached["parity"], "passed": True, "exact_argmax": True}
    clone["arms"]["native_cached"] = cached
    parsed = validator._validate_row(clone, case, "phi3", "gh200", captures, wrong)
    parsed["parity"] = parity
    return parsed


def _training(run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
              ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    schedule = payload["schedule"]
    evidence: dict[str, Any] = {}
    endpoints: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        root = run / "recipient/training" / arm
        rows = _jsonl(root / "updates.jsonl")
        if len(rows) != 512:
            raise ComparisonError(f"{arm} update count changed")
        for expected, row in zip(schedule, rows, strict=True):
            if ({key: row.get(key) for key in ("step", "epoch", "case_id")} != expected
                    or row.get("objective") != protocol["objectives"][arm]
                    or row.get("optimizer_updates") != 1 or row.get("source_frozen") is not True
                    or row.get("recipient_frozen") is not True):
                raise ComparisonError(f"{arm} update identity changed")
            ce = _finite(row.get("ce"), "CE")
            kl = _finite(row.get("kl_native_to_mapped"), "KL")
            mse = _finite(row.get("normalized_prefix_cache_mse"), "MSE")
            spec = protocol["objectives"][arm]
            expected_loss = (spec["ce_coefficient"] * ce
                + spec["kl_native_to_mapped_coefficient"] * kl
                + spec["normalized_prefix_cache_mse_coefficient"] * mse)
            if (abs(_finite(row.get("loss"), "loss") - expected_loss) > 1e-5
                    or _finite(row.get("pre_clip_grad_norm"), "gradient") <= 0):
                raise ComparisonError(f"{arm} objective arithmetic changed")
        before = _manifest(root / "adapter-before.json", f"{arm} adapter before")
        after = _manifest(root / "adapter-after.json", f"{arm} adapter after")
        if before == after:
            raise ComparisonError(f"{arm} endpoint unchanged")
        if _json(root / "model-before.json") != _json(root / "model-after.json"):
            raise ComparisonError(f"{arm} changed frozen Phi")
        if _json(root / "cleanup.json") != {"allocated_bytes": 0, "reserved_bytes": 0,
                                             "strict_zero": True}:
            raise ComparisonError(f"{arm} cleanup changed")
        reset = _json(root / "arm-reset.json")
        if (reset.get("seed") != 2026100106 or reset.get("starting_checkpoint") != protocol["starting_checkpoint"]
                or reset.get("schedule_sha256") != canonical(schedule)
                or reset.get("optimizer_fresh") is not True
                or reset.get("objective") != protocol["objectives"][arm]):
            raise ComparisonError(f"{arm} reset evidence changed")
        if _json(root / "step-00000.json") != protocol["starting_checkpoint"]:
            raise ComparisonError(f"{arm} checkpoint zero changed")
        checkpoints = {}
        for step in (128, 512):
            record = _json(root / f"step-{step:05d}.json")
            checkpoints[str(step)] = _bound(record, f"{arm} step {step}")
        complete = _json(root / "ARM-COMPLETE.json")
        summary = _json(root / "training-summary.json")
        if (complete.get("arm") != arm or complete.get("updates") != 512
                or complete.get("optimizer_deallocated") is not True
                or complete.get("checkpoint") != checkpoints["512"]
                or complete.get("quality_certified") is not False
                or complete.get("promotion_allowed") is not False):
            raise ComparisonError(f"{arm} completion changed")
        totals = ("teacher_forward_calls", "mapped_forward_calls", "source_mappings",
                  "optimizer_updates")
        if (summary.get("objective") != protocol["objectives"][arm]
                or summary.get("updates") != 512 or summary.get("epochs") != 32
                or summary.get("cases_per_epoch") != 16 or summary.get("unique_cases") != 16
                or any(summary.get(key) != 512 for key in totals)
                or summary.get("starting_manifest_sha256") != before["manifest_sha256"]
                or summary.get("endpoint_manifest_sha256") != after["manifest_sha256"]
                or summary.get("schedule_sha256") != canonical(schedule)
                or summary.get("checkpoint") != checkpoints["512"]
                or summary.get("quality_certified") is not False
                or summary.get("promotion_allowed") is not False):
            raise ComparisonError(f"{arm} training summary changed")
        endpoints[arm] = checkpoints["512"]
        evidence[arm] = {"updates": binding(root / "updates.jsonl"),
            "summary": binding(root / "training-summary.json"), "checkpoints": checkpoints,
            "before_manifest_sha256": before["manifest_sha256"],
            "after_manifest_sha256": after["manifest_sha256"]}
    barrier = _json(run / "recipient/ENDPOINTS-FROZEN.json")
    if (barrier.get("starting_checkpoint") != protocol["starting_checkpoint"]
            or barrier.get("endpoints") != endpoints
            or barrier.get("train_evaluation_observed") is not False
            or barrier.get("quality_certified") is not False):
        raise ComparisonError("endpoint freeze barrier changed")
    if len({evidence[arm]["before_manifest_sha256"] for arm in ARMS}) != 1:
        raise ComparisonError("training arms did not start identically")
    return evidence, endpoints


def _evaluation(run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any],
                captures: dict[str, Any], endpoints: Mapping[str, Any]
                ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_validator()
    wrong = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    parsed: dict[str, list[dict[str, Any]]] = {}
    evidence: dict[str, Any] = {}
    checkpoints = {"starting_checkpoint": protocol["starting_checkpoint"], **endpoints}
    for candidate in CANDIDATES:
        root = run / "recipient/evaluation" / candidate
        raw = _jsonl(root / "measurements.jsonl")
        if (len(raw) != 16 or [row.get("case_id") for row in raw] != payload["case_ids"]
                or any(row.get("candidate") != candidate or row.get("optimizer_updates") != 0
                       or row.get("checkpoint_sha256") != checkpoints[candidate]["sha256"]
                       or row.get("quality_certified") is not False
                       or row.get("promotion_allowed") is not False for row in raw)):
            raise ComparisonError(f"{candidate} TRAIN evaluation inventory changed")
        parsed[candidate] = [_parsed_row(validator, row, case, captures, wrong)
                             for row, case in zip(raw, payload["cases"], strict=True)]
        before, after = _json(root / "adapter-before.json"), _json(root / "adapter-after.json")
        if before != after or not isinstance(before, list) or len(before) != 2:
            raise ComparisonError(f"{candidate} evaluation changed adapters")
        evidence[candidate] = {"measurements": binding(root / "measurements.jsonl"),
            "adapter_before": binding(root / "adapter-before.json"),
            "adapter_after": binding(root / "adapter-after.json"),
            "default_control": binding(root / "default-weight-control.json")}
    for candidate in ARMS:
        for start, row in zip(parsed["starting_checkpoint"], parsed[candidate], strict=True):
            if (start["case_id"] != row["case_id"] or start["target_ids"] != row["target_ids"]
                    or start["native_argmax"] != row["native_argmax"]
                    or start["native_logits_sha256"] != row["native_logits_sha256"]
                    or abs(start["native_nll"] - row["native_nll"]) > 1e-4):
                raise ComparisonError("native reference changed between candidates")
    return parsed, evidence


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    buckets: dict[str, Any] = {}
    labels: list[str] = []
    for bucket in BUCKETS:
        selected = {candidate: [row for row in rows[candidate] if row["bucket"] == bucket]
                    for candidate in CANDIDATES}
        if any(len(value) != 8 for value in selected.values()):
            raise ComparisonError("TRAIN bucket inventory changed")
        metrics = {}
        passes = {}
        for candidate, values in selected.items():
            mapped = [row["arms"]["mapped_correct_source"] for row in values]
            mean_kl = fmean(row["kl"] for row in mapped)
            controls = {control: {"mean_nll_advantage_over_mapped":
                fmean(row["arms"][control]["nll_delta"] for row in values)
                - fmean(item["nll_delta"] for item in mapped),
                "mean_kl_advantage_over_mapped":
                fmean(row["arms"][control]["kl"] for row in values)
                - mean_kl} for control in CONTROLS}
            metrics[candidate] = {"mean_mapped_nll_delta": fmean(row["nll_delta"] for row in mapped),
                "mean_mapped_native_kl": mean_kl, "fit_criterion_passed": mean_kl <= 0.02,
                "control_advantages": controls,
                "original_strict_parity_failure_count": sum(not row["parity"]["passed"] for row in values)}
            passes[candidate] = mean_kl <= 0.02
        if passes["starting_checkpoint"]:
            label = "ALREADY_FIT_CEILING_NO_ATTRIBUTION"
        else:
            pattern = tuple(passes[arm] for arm in ARMS)
            if pattern == (False, True, True):
                label = "CE_BIAS_CONSISTENT_ON_TRAIN_FIT"
            elif pattern == (False, False, True):
                label = "CACHE_REGULARIZER_BIAS_CONSISTENT_ON_TRAIN_FIT"
            elif pattern == (True, True, True):
                label = "ALL_OBJECTIVES_FIT_TRAIN"
            elif pattern == (False, False, False):
                label = "FIT_NOT_DEMONSTRATED"
            else:
                label = "MIXED_OBJECTIVE_PATTERN"
        labels.append(label)
        buckets[bucket] = {"candidates": metrics, "interpretation": label,
            "baseline_failed_same_criterion": not passes["starting_checkpoint"]}
    return {"buckets": buckets,
        "overall_interpretation": labels[0] if len(set(labels)) == 1 else "MIXED_ACROSS_BUCKETS",
        "fit_threshold": 0.02, "controls_descriptive_only": True,
        "winner_selected": False, "quality_certified": False,
        "route_qualified": False, "promotion_allowed": False}


def compare(run: Path, protocol_path: Path, expected_sha: str) -> dict[str, Any]:
    if sha(protocol_path) != expected_sha:
        raise ComparisonError("protocol changed")
    protocol = _json(protocol_path)
    data_path = HERE / "cases-v1.json"
    _local_binding(protocol.get("data"), data_path, "data")
    payload = _json(data_path)
    if (not run.is_dir() or (run / "FAILED.json").exists()
            or (run / "recipient/stage-error.json").exists()):
        raise ComparisonError("run absent or failed")
    result_path = run / "result.json"
    result = _json(result_path)
    work = _json(run / "WORK-COMPLETE.json")
    if (result.get("schema") != "natural-training-fit-diagnostic-result/v1"
            or result.get("source_captures") != 16 or result.get("training_arms") != 3
            or result.get("train_cases_per_candidate") != 16
            or result.get("evaluation_candidates") != 4
            or result.get("training_only") is not True
            or result.get("fit_diagnostic_only") is not True
            or result.get("winner_selected") is not False
            or result.get("quality_certified") is not False
            or result.get("route_qualified") is not False
            or result.get("promotion_allowed") is not False
            or result.get("protocol_sha256") != expected_sha
            or work.get("result_sha256") != sha(result_path)
            or work.get("protocol_sha256") != expected_sha
            or work.get("training_only") is not True
            or work.get("fit_diagnostic_only") is not True
            or work.get("qualification_allowed") is not False
            or work.get("winner_selected") is not False
            or work.get("quality_certified") is not False
            or work.get("route_qualified") is not False
            or work.get("promotion_allowed") is not False):
        raise ComparisonError("result envelope changed")
    captures_path = run / "source/captures.json"
    captures = _json(captures_path)
    if set(captures) != set(payload["case_ids"]) or len(captures) != 16:
        raise ComparisonError("source capture inventory changed")
    source = run / "source"
    if (_json(source / "cleanup.json") != {"allocated_bytes": 0, "reserved_bytes": 0,
                                            "strict_zero": True}
            or _json(source / "parameter-before.json") != _json(source / "parameter-after.json")):
        raise ComparisonError("source model or cleanup changed")
    training, endpoints = _training(run, protocol, payload)
    rows, evaluation = _evaluation(run, protocol, payload, captures, endpoints)
    recipient = _json(run / "recipient/result.json")
    if (recipient.get("training_endpoints") != endpoints or recipient.get("training_only") is not True
            or recipient.get("fit_diagnostic_only") is not True
            or recipient.get("qualification_allowed") is not False
            or recipient.get("winner_selected") is not False
            or recipient.get("quality_certified") is not False
            or recipient.get("route_qualified") is not False
            or recipient.get("promotion_allowed") is not False):
        raise ComparisonError("recipient result changed")
    recipient_root = run / "recipient"
    if (_json(recipient_root / "cleanup.json") != {"allocated_bytes": 0, "reserved_bytes": 0,
                                                    "strict_zero": True}
            or _json(recipient_root / "parameter-before.json")
            != _json(recipient_root / "parameter-after.json")):
        raise ComparisonError("recipient model or cleanup changed")
    progress = _jsonl(run / "resource-observations.jsonl")
    expected_progress = ([('source_capture', None, step, 16) for step in range(1, 17)]
        + [('training', arm, step, 512) for arm in ARMS for step in range(1, 513)]
        + [('evaluation', candidate, step, 16) for candidate in CANDIDATES for step in range(1, 17)])
    observed_progress = [(row.get("progress", {}).get("stage"),
        row.get("progress", {}).get("arm", row.get("progress", {}).get("candidate")),
        row.get("progress", {}).get("completed"), row.get("progress", {}).get("total"))
        for row in progress]
    if observed_progress != expected_progress:
        raise ComparisonError("execution progress inventory changed")
    return {"schema": SCHEMA, "protocol": binding(protocol_path), "data": binding(data_path),
        "run": str(run.resolve()), "training": training, "evaluation": evaluation,
        "decision": summarize(rows), "training_only": True, "fit_diagnostic_only": True,
        "qualification_allowed": False, "winner_selected": False,
        "quality_certified": False, "route_qualified": False, "promotion_allowed": False}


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
    with args.output.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
