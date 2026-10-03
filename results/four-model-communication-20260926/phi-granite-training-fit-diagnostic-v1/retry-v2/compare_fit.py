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

SCHEMA = "phi-granite-training-fit-diagnostic-retry-v2-comparison/v1"
ARMS = ("ce_kl_cache", "kl_cache", "pure_kl")
CANDIDATES = ("starting_checkpoint", *ARMS)
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper")
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
START = {"bytes": 616454265,
         "sha256": "ead60c765403e222f2695e2f6c81401aecbc1c6243e94b996e0bcd228ce26fff"}
SOURCE_PROTOCOL_SHA = "947255dac3ad5fbb9eed0d5b20a54a962b4a4143b247da20143535ade9a02817"
TRAINING_ACCEPTANCE_SHA = "d6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50"
EVALUATION_ACCEPTANCE_SHA = "13a341749330fbe7a444bd60770014b6c95f45235173eed618448b7e467837e0"
EVALUATION_COMPARISON_SHA = "c5bda842db672ffa15e88fcb7d263a1523eb69f47ae7d10f0c48dbbfa50d57f6"
ATTEMPT1_PROTOCOL_SHA = "3e3680b043a02f7a9ebcc5185efdc47f12f6997fe97382f54685cd68dd3820ce"
ATTEMPT1_FAILURE_SHA = "daa2090c0772a015e14208e8547e549a21ad2df69edc5840cd0ab5c7e5349530"
ATTEMPT1_FAILURE_ACCEPTANCE_SHA = "d775fa907ff4d7abefb175f12cb6569f403cf57bb2fb48dd778d337d18993fba"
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


def _valid_barrier(value: Any) -> bool:
    if (not isinstance(value, dict)
            or value.get("sequence") != ["gc.collect", "cuda.synchronize",
                "cuda.empty_cache", "cuda.synchronize"]
            or set(value) != {"sequence", "before", "after", "observed_peak_allocated",
                              "observed_peak_reserved"}):
        return False
    for phase in ("before", "after"):
        row = value.get(phase)
        if (not isinstance(row, dict) or set(row) != {"allocated", "reserved"}
                or any(isinstance(item, bool) or not isinstance(item, int) or item < 0
                       for item in row.values())
                or row["reserved"] < row["allocated"]):
            return False
    if any(isinstance(value[key], bool) or not isinstance(value[key], int) or value[key] < 0
           for key in ("observed_peak_allocated", "observed_peak_reserved")):
        return False
    return (value["after"]["allocated"] <= value["before"]["allocated"]
            and value["after"]["reserved"] <= value["before"]["reserved"])


def _resources(value: Any, protocol: Mapping[str, Any], run_pid: int) -> None:
    if not isinstance(value, dict):
        raise ComparisonError("resource observation changed")
    cuda = protocol["cuda"]
    gpu, host, processes = value.get("gpu"), value.get("host_memory"), value.get("processes")
    if (not isinstance(gpu, dict) or gpu.get("uuid") != cuda["gpu_uuid"]
            or not isinstance(host, dict) or not isinstance(processes, list)
            or _finite(value.get("unix"), "resource timestamp") <= 0
            or not isinstance(value.get("own_bytes"), int)
            or value["own_bytes"] < 0 or value["own_bytes"] > cuda["process_ceiling_bytes"]
            or not isinstance(value.get("free_disk_bytes"), int)
            or value["free_disk_bytes"] < cuda["disk_reserve_bytes"]
            or host.get("process_rss_bytes", cuda["process_rss_ceiling_bytes"] + 1)
            > cuda["process_rss_ceiling_bytes"]):
        raise ComparisonError("resource limits changed")
    allowed = {cuda["protected_pid"], run_pid}
    if any(not isinstance(row, dict) or row.get("pid") not in allowed
           or not isinstance(row.get("used_bytes"), int) or row["used_bytes"] < 0
           for row in processes):
        raise ComparisonError("foreign GPU process observed")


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


def _manifest_value(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (observed != canonical(body) or not isinstance(tensors, list) or not tensors
            or value.get("tensor_count") != len(tensors)
            or any(not isinstance(row, dict) or row.get("finite") is not True
                   for row in tensors)):
        raise ComparisonError(f"{label} manifest changed")
    return value


def _control(root: Path, expected_manifest_sha256: str) -> dict[str, Any]:
    before = _json(root / "adapter-before.json")
    after = _json(root / "adapter-after.json")
    if before != after or not isinstance(before, list) or len(before) != 2:
        raise ComparisonError("candidate/default manifests changed during TRAIN evaluation")
    for index, manifest in enumerate(before):
        _manifest_value(manifest, f"evaluation adapter {index}")
    if before[0]["manifest_sha256"] != expected_manifest_sha256:
        raise ComparisonError("evaluation candidate differs from frozen checkpoint")
    control = _json(root / "default-weight-control.json")
    if (control.get("control") != "frozen_untrained_mapper" or control.get("seed") != 2026093004
            or control.get("adapter_class") != "PositionAwareAdapter"
            or control.get("dimensions") != {"source_layers": 32, "source_width": 6144,
                "target_layers": 40, "target_width": 2048, "rank": 256,
                "residual_rank": 64}
            or control.get("dtype") != "float32"
            or control.get("endpoint_parameters_copied") is not False
            or control.get("buffer_values_equal") is not True
            or control.get("buffer_storage_aliased") is not False
            or control.get("parameter_storage_aliased") is not False
            or control.get("training") is not False
            or control.get("all_parameters_frozen") is not True
            or control.get("position_feature_schema") != "mesh-alignment-geometry/v1"
            or control.get("position_feature_width") != 8
            or control.get("copied_buffers") != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
            or control.get("normalization_buffers") != ["x_mean", "x_scale", "y_mean", "y_scale"]
            or control.get("parameter_initialization") != "adapter_class_default_initialization"
            or control.get("parameter_names") != ["bias", "decoder", "encoder",
                "film_scale_bias", "film_scale_weight", "film_shift_bias",
                "film_shift_weight", "residual_down", "residual_up"]
            or not isinstance(control.get("normalization_sha256"), str)
            or len(control["normalization_sha256"]) != 64):
        raise ComparisonError("default control construction changed")
    return {"measurements": binding(root / "measurements.jsonl"),
        "adapter_before": binding(root / "adapter-before.json"),
        "adapter_after": binding(root / "adapter-after.json"),
        "default_control": binding(root / "default-weight-control.json"),
        "candidate_manifest_sha256": before[0]["manifest_sha256"]}


def _protocol(protocol: Any, protocol_path: Path, payload: Mapping[str, Any]) -> Mapping[str, Any]:
    objectives = {"ce_kl_cache": {"label": "ce_kl_cache", "ce_coefficient": 1.0,
            "kl_native_to_mapped_coefficient": 1.0,
            "normalized_prefix_cache_mse_coefficient": 0.02},
        "kl_cache": {"label": "kl_cache", "ce_coefficient": 0.0,
            "kl_native_to_mapped_coefficient": 1.0,
            "normalized_prefix_cache_mse_coefficient": 0.02},
        "pure_kl": {"label": "pure_kl", "ce_coefficient": 0.0,
            "kl_native_to_mapped_coefficient": 1.0,
            "normalized_prefix_cache_mse_coefficient": 0.0}}
    if (not isinstance(protocol, dict)
            or protocol.get("schema") != "phi-granite-training-fit-diagnostic-retry-v2-protocol/v1"
            or protocol.get("worker_id") != "h100" or protocol.get("seed") != 2026100107
            or protocol.get("case_count") != 16 or protocol.get("train_cases") != 16
            or protocol.get("dev_cases") != 0 or protocol.get("updates_per_arm") != 512
            or protocol.get("training_arms") != list(ARMS)
            or protocol.get("evaluation_candidates") != list(CANDIDATES)
            or protocol.get("comparison_baselines") != ["starting_checkpoint"]
            or protocol.get("measurement_arms") != ["native_cached", "mapped_correct_source",
                "physical_source_zero", "shuffled_source", "frozen_untrained_mapper"]
            or protocol.get("source_alias") != "phi3"
            or protocol.get("target_alias") != "granite"
            or protocol.get("source_load_dtype") != "float16"
            or protocol.get("target_load_dtype") != "float16"
            or protocol.get("target_execution_dtype") != "float32"
            or protocol.get("attention") != "eager"
            or protocol.get("dimensions") != {"source_layers": 32, "source_width": 6144,
                "target_layers": 40, "target_width": 2048, "rank": 256,
                "residual_rank": 64}
            or protocol.get("parity") != PARITY
            or protocol.get("checkpoint_steps") != [0, 128, 512]
            or protocol.get("endpoint_step") != 512
            or protocol.get("objectives") != objectives
            or protocol.get("optimizer") != {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0}
            or protocol.get("timeout_seconds") != 5400
            or protocol.get("operator_timeout_seconds") != 5460
            or protocol.get("stage_timeout_seconds")
            != {"source": 600, "training": 3600, "evaluation": 900}
            or protocol.get("fit_criterion_per_bucket") != {"maximum_mean_native_kl": 0.02}
            or protocol.get("interpretation") != {"baseline_must_fail_same_bucket": True,
                "controls_descriptive_only": True, "winner_selected": False}
            or protocol.get("starting_checkpoint", {}).get("sha256") != START["sha256"]
            or protocol.get("starting_checkpoint", {}).get("bytes") != START["bytes"]
            or protocol.get("training_schedule_sha256") != canonical(payload["schedule"])
            or protocol.get("evaluation_case_ids_sha256") != canonical(payload["case_ids"])
            or protocol.get("training_authorized") is not True
            or protocol.get("evaluation_before_endpoints_frozen") is not False
            or protocol.get("training_only") is not True
            or protocol.get("fit_diagnostic_only") is not True
            or protocol.get("qualification_allowed") is not False
            or protocol.get("quality_certified") is not False
            or protocol.get("route_qualified") is not False
            or protocol.get("promotion_allowed") is not False):
        raise ComparisonError("prospective TRAIN fitting contract changed")
    comparator = protocol.get("code", {}).get("comparator")
    _local_binding(comparator, Path(__file__).resolve(), "comparator")
    expected_prerequisites = {
        "source_checkpoint_protocol": SOURCE_PROTOCOL_SHA,
        "source_training_acceptance": TRAINING_ACCEPTANCE_SHA,
        "source_evaluation_acceptance": EVALUATION_ACCEPTANCE_SHA,
        "source_evaluation_comparison": EVALUATION_COMPARISON_SHA,
        "attempt1_protocol": ATTEMPT1_PROTOCOL_SHA,
        "attempt1_failure_completion": ATTEMPT1_FAILURE_SHA,
        "attempt1_failure_acceptance": ATTEMPT1_FAILURE_ACCEPTANCE_SHA,
    }
    for key, expected in expected_prerequisites.items():
        if _bound(protocol.get(key), key).get("sha256") != expected:
            raise ComparisonError(f"{key} changed")
    if protocol_path.resolve() == Path(__file__).resolve():
        raise ComparisonError("protocol path aliases comparator")
    return protocol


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
    parsed = validator._validate_row(clone, case, "granite", "gh200", captures, wrong)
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
        if (reset.get("seed") != 2026100107 or reset.get("starting_checkpoint") != protocol["starting_checkpoint"]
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
            expected_path = (Path(str(protocol["output_root"])) / "run-v1/recipient/training"
                             / arm / f"step-{step:05d}.pt")
            if Path(record["path"]) != expected_path:
                raise ComparisonError(f"{arm} step {step} path changed")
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
        if (any(_finite(summary.get(key), f"{arm} {key}") <= 0 for key in
                ("first_loss", "last_loss", "minimum_pre_clip_grad_norm",
                 "maximum_pre_clip_grad_norm"))
                or summary["minimum_pre_clip_grad_norm"]
                > summary["maximum_pre_clip_grad_norm"]):
            raise ComparisonError(f"{arm} training summary numeric evidence changed")
        endpoints[arm] = checkpoints["512"]
        evidence[arm] = {"updates": binding(root / "updates.jsonl"),
            "summary": binding(root / "training-summary.json"), "checkpoints": checkpoints,
            "before_manifest_sha256": before["manifest_sha256"],
            "after_manifest_sha256": after["manifest_sha256"]}
    barrier = _json(run / "recipient/ENDPOINTS-FROZEN.json")
    if (set(barrier) != {"unix", "starting_checkpoint", "endpoints",
            "starting_manifest_sha256", "train_evaluation_observed", "quality_certified"}
            or _finite(barrier.get("unix"), "endpoint barrier time") <= 0
            or barrier.get("starting_checkpoint") != protocol["starting_checkpoint"]
            or barrier.get("endpoints") != endpoints
            or barrier.get("starting_manifest_sha256")
            != evidence[ARMS[0]]["before_manifest_sha256"]
            or barrier.get("train_evaluation_observed") is not False
            or barrier.get("quality_certified") is not False):
        raise ComparisonError("endpoint freeze barrier changed")
    if len({evidence[arm]["before_manifest_sha256"] for arm in ARMS}) != 1:
        raise ComparisonError("training arms did not start identically")
    evidence["barrier_unix"] = barrier["unix"]
    return evidence, endpoints


def _evaluation(run: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any],
                captures: dict[str, Any], endpoints: Mapping[str, Any],
                training: Mapping[str, Any]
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
        expected_manifest = (training[ARMS[0]]["before_manifest_sha256"]
            if candidate == "starting_checkpoint"
            else training[candidate]["after_manifest_sha256"])
        memory = _jsonl(root / "memory-observations.jsonl")
        if (len(memory) != 16
                or [row.get("case_id") for row in memory] != payload["case_ids"]
                or [row.get("case_index") for row in memory] != list(range(1, 17))
                or any(row.get("candidate") != candidate
                       or not _valid_barrier(row.get("barrier")) for row in memory)):
            raise ComparisonError(f"{candidate} memory barrier inventory changed")
        evidence[candidate] = {**_control(root, expected_manifest),
            "memory_observations": binding(root / "memory-observations.jsonl")}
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
    data_path = HERE / "cases-v1.json"
    payload = _json(data_path)
    protocol = _protocol(_json(protocol_path), protocol_path, payload)
    _local_binding(protocol.get("data"), data_path, "data")
    if (not run.is_dir() or (run / "FAILED.json").exists()
            or (run / "recipient/stage-error.json").exists()):
        raise ComparisonError("run absent or failed")
    result_path = run / "result.json"
    result = _json(result_path)
    work = _json(run / "WORK-COMPLETE.json")
    if (result.get("schema") != "phi-granite-training-fit-diagnostic-retry-v2-result/v1"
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
    for case in payload["cases"]:
        capture = captures[case["id"]]
        if (not isinstance(capture, dict)
                or capture.get("article_sha256") != case["article_sha256"]
                or not isinstance(capture.get("shape"), list)):
            raise ComparisonError("source capture identity changed")
        _bound(capture.get("file"), "source capture")
    source = run / "source"
    if (_json(source / "cleanup.json") != {"allocated_bytes": 0, "reserved_bytes": 0,
                                            "strict_zero": True}
            or _json(source / "parameter-before.json") != _json(source / "parameter-after.json")):
        raise ComparisonError("source model or cleanup changed")
    training, endpoints = _training(run, protocol, payload)
    rows, evaluation = _evaluation(run, protocol, payload, captures, endpoints, training)
    recipient = _json(run / "recipient/result.json")
    result_rows = recipient.get("results")
    if (recipient.get("models_frozen") is not True
            or recipient.get("source_files_unchanged") is not True
            or recipient.get("updates_per_arm") != 512
            or recipient.get("training_endpoints") != endpoints
            or not isinstance(result_rows, dict) or set(result_rows) != set(CANDIDATES)
            or recipient.get("training_only") is not True
            or recipient.get("fit_diagnostic_only") is not True
            or recipient.get("qualification_allowed") is not False
            or recipient.get("winner_selected") is not False
            or recipient.get("quality_certified") is not False
            or recipient.get("route_qualified") is not False
            or recipient.get("promotion_allowed") is not False):
        raise ComparisonError("recipient result changed")
    checkpoints = {"starting_checkpoint": protocol["starting_checkpoint"], **endpoints}
    for candidate in CANDIDATES:
        record = result_rows[candidate]
        local_measurements = run / "recipient/evaluation" / candidate / "measurements.jsonl"
        if (not isinstance(record, dict) or set(record) != {
                "rows", "checkpoint", "measurements", "memory_observations",
                "candidate_manifest_sha256"}
                or record.get("rows") != 16 or record.get("checkpoint") != checkpoints[candidate]
                or record.get("measurements", {}).get("bytes") != local_measurements.stat().st_size
                or record.get("measurements", {}).get("sha256") != sha(local_measurements)
                or record.get("memory_observations") != evaluation[candidate]["memory_observations"]
                or record.get("candidate_manifest_sha256")
                != evaluation[candidate]["candidate_manifest_sha256"]):
            raise ComparisonError("recipient evaluation receipt changed")
    source_after_path = run / "recipient/source-files-after.json"
    source_after = _json(source_after_path)
    expected_source_files = {case_id: captures[case_id]["file"] for case_id in payload["case_ids"]}
    if (source_after != {"case_ids": payload["case_ids"], "files": expected_source_files,
                         "source_files_unchanged": True}
            or recipient.get("source_files_after") != {"rows": 16,
                "sha256": sha(source_after_path), "bytes": source_after_path.stat().st_size}):
        raise ComparisonError("source-file post-training receipt changed")
    recipient_root = run / "recipient"
    if (_json(recipient_root / "cleanup.json") != {"allocated_bytes": 0, "reserved_bytes": 0,
                                                    "strict_zero": True}
            or _json(recipient_root / "parameter-before.json")
            != _json(recipient_root / "parameter-after.json")):
        raise ComparisonError("recipient model or cleanup changed")
    progress = _jsonl(run / "resource-observations.jsonl")
    run_record = _json(run / "RUN.json")
    run_pid = run_record.get("pid")
    if isinstance(run_pid, bool) or not isinstance(run_pid, int) or run_pid <= 0:
        raise ComparisonError("run PID changed")
    expected_progress = ([('source_capture', None, step, 16) for step in range(1, 17)]
        + [('training', arm, step, 512) for arm in ARMS for step in range(1, 513)]
        + [('evaluation', candidate, step, 16) for candidate in CANDIDATES for step in range(1, 17)])
    observed_progress = [(row.get("progress", {}).get("stage"),
        row.get("progress", {}).get("arm", row.get("progress", {}).get("candidate")),
        row.get("progress", {}).get("completed"), row.get("progress", {}).get("total"))
        for row in progress]
    if observed_progress != expected_progress:
        raise ComparisonError("execution progress inventory changed")
    for row in progress:
        _resources(row.get("resources"), protocol, run_pid)
    if (any(_finite(row.get("unix"), "progress timestamp") <= 0 for row in progress)
            or any(_finite(row.get("unix"), "evaluation timestamp")
                   < float(training["barrier_unix"])
                   for row in progress if row.get("progress", {}).get("stage") == "evaluation")):
        raise ComparisonError("TRAIN evaluation did not follow the endpoint freeze barrier")
    training_progress = [row["progress"] for row in progress
                         if row.get("progress", {}).get("stage") == "training"]
    for row in training_progress:
        memory = row.get("post_update_memory_barrier")
        if not _valid_barrier(memory):
            raise ComparisonError("post-update memory barrier changed")
    evaluation_progress = [row["progress"] for row in progress
                           if row.get("progress", {}).get("stage") == "evaluation"]
    if any(not _valid_barrier(row.get("post_case_memory_barrier"))
           for row in evaluation_progress):
        raise ComparisonError("post-case memory barrier changed")
    return {"schema": SCHEMA, "protocol": binding(protocol_path), "data": binding(data_path),
        "run": str(run.resolve()), "training": training, "evaluation": evaluation,
        "decision": summarize(rows), "training_only": True, "fit_diagnostic_only": True,
        "qualification_allowed": False, "winner_selected": False,
        "quality_certified": False, "route_qualified": False, "promotion_allowed": False,
        "physical_checkpoint_bytes_retrieved": False,
        "execution_independent_acceptance_pending": True}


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
