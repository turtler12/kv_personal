"""Validate and compare completed two-host native-relative transfer results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
from typing import Any


SCHEMA = "native-relative-transfer-comparison/v1"
ARMS = [
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
]
BUCKETS = ("approximately-256", "approximately-512")
ALIASES = {"gh200": ("phi3",), "h100": ("phi3", "granite", "olmo2")}
PROTOCOL_SHA256 = {
    "gh200": "437a028d6df133cfe20908fa44c44402963e9b74b6e0e02844cbca96defda505",
    "h100": "d6a571aa41eaf8763d167431e11cfc38dcb06e0c97e22714cb16034be99cf87a",
}
DATA_SHA256 = "4ee43b165486c1f163fb3a3a5709789b355b5695bf38accde301ebce8ae461eb"
PLAN_SHA256 = "6ee392ebfbd1222782769867bb5440e59bce431a2c42d241789cd5a6d2a77b26"


class ComparisonError(ValueError):
    """Raised when execution or provenance evidence is incomplete."""


HERE = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSON: {path}") from error


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError(f"{label} must be finite")
    return float(value)


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha256(path)}


def _local_binding(record: Any, local: Path, *, label: str) -> dict[str, Any]:
    if not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}:
        raise ComparisonError(f"{label} binding fields changed")
    if (
        not local.is_file()
        or local.stat().st_size != record["bytes"]
        or _sha256(local) != record["sha256"]
        or Path(str(record["path"])).name != local.name
    ):
        raise ComparisonError(f"{label} binding differs from retrieved file")
    return _binding(local)


def _manifest(path: Path, *, label: str) -> dict[str, Any]:
    value = _json(path)
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} parameter manifest is not finite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    if not isinstance(observed, str) or observed != _canonical(body):
        raise ComparisonError(f"{label} parameter manifest digest differs")
    tensors = value.get("tensors")
    if (
        not isinstance(tensors, list)
        or value.get("tensor_count") != len(tensors)
        or not tensors
        or any(not isinstance(row, dict) or row.get("finite") is not True for row in tensors)
    ):
        raise ComparisonError(f"{label} parameter tensor inventory changed")
    return value


def _cleanup(path: Path, *, label: str) -> dict[str, Any]:
    value = _json(path)
    if (
        not isinstance(value, dict)
        or value.get("strict_zero") is not True
        or value.get("allocated_bytes") != 0
        or value.get("reserved_bytes") != 0
    ):
        raise ComparisonError(f"{label} cleanup is not strict zero")
    return value


def _load_frozen_inputs() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    protocols: dict[str, dict[str, Any]] = {}
    for host in ("gh200", "h100"):
        path = HERE / "upload-v1" / f"protocol-{host}-v1.json"
        if _sha256(path) != PROTOCOL_SHA256[host]:
            raise ComparisonError(f"{host} frozen protocol changed")
        value = _json(path)
        if (
            value.get("worker_id") != host
            or value.get("data", {}).get("sha256") != DATA_SHA256
            or value.get("plan", {}).get("sha256") != PLAN_SHA256
            or value.get("parity")
            != {"exact_argmax": True, "kl_tolerance": 1e-5, "nll_tolerance": 1e-4}
            or value.get("diagnostic_gates_per_bucket")
            != {
                "correct_source_nll_and_kl_strictly_lower_than_each_control": True,
                "mapped_kl_maximum": 0.02,
                "mapped_nll_delta_maximum": 0.02,
            }
            or value.get("cross_host_phi_gate")
            != {
                "exact_native_argmax": True,
                "exact_parameters": True,
                "exact_target_ids": True,
                "maximum_nll_difference": 0.001,
            }
        ):
            raise ComparisonError(f"{host} frozen scientific contract changed")
        protocols[host] = value
    data_path = HERE / "cases-v1.json"
    if _sha256(data_path) != DATA_SHA256:
        raise ComparisonError("frozen case payload changed")
    payload = _json(data_path)
    cases = payload.get("cases")
    if (
        not isinstance(cases, list)
        or len(cases) != 32
        or len({row.get("id") for row in cases}) != 32
        or payload.get("prefix_buckets") != {bucket: 16 for bucket in BUCKETS}
    ):
        raise ComparisonError("frozen case inventory changed")
    return protocols, payload


def _trace_row(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict):
        raise ComparisonError(f"{label} must contain exactly one trace row")
    return value[0]


def _validate_native_evidence(
    row: dict[str, Any], expected: dict[str, Any], alias: str
) -> tuple[list[int], list[int]]:
    prefix_tokens = expected["prefix_ids"]["count"]
    target_ids = row.get("target_ids")
    if (
        isinstance(target_ids, (str, bytes))
        or not isinstance(target_ids, list)
        or len(target_ids) != 64
        or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in target_ids)
        or _canonical(target_ids) != expected["target_ids"]["sha256"]
        or row.get("target_ids_sha256") != expected["target_ids"]["sha256"]
    ):
        raise ComparisonError(f"{alias}/{row.get('case_id')} target IDs changed")
    proof = row.get("native_proof")
    if not isinstance(proof, dict):
        raise ComparisonError("native proof is missing")
    consumed = proof.get("consumed_input_ids")
    if not isinstance(consumed, list) or len(consumed) != prefix_tokens + 64:
        raise ComparisonError("native proof token inventory changed")
    prefix_ids, suffix_ids = consumed[:prefix_tokens], consumed[prefix_tokens:]
    if (
        _canonical(prefix_ids) != expected["prefix_ids"]["sha256"]
        or suffix_ids[1:] != target_ids[:-1]
        or proof.get("target_ids") != target_ids
        or proof.get("execution_kind") != "native_full"
        or proof.get("prefix_tokens") != prefix_tokens
        or proof.get("cache_tokens_consumed") != 0
        or proof.get("input_tokens") != prefix_tokens + 64
        or proof.get("input_ids_sha256") != _canonical([consumed])
        or proof.get("target_ids_sha256") != _canonical([target_ids])
        or proof.get("scored_tokens") != 64
    ):
        raise ComparisonError("native proof differs from frozen render")
    native = _trace_row(row.get("native_trace"), label="native_trace")
    if (
        native.get("model_id") != alias
        or native.get("purpose") != "native_full"
        or native.get("input_tokens") != prefix_tokens + 64
        or native.get("input_ids_sha256") != _canonical([consumed])
        or native.get("cache_present") is not False
        or native.get("cache_seq_length") != 0
        or native.get("prefix_tokens_forwarded") != prefix_tokens
        or native.get("used_native_prefix") is not True
        or native.get("generated_native_prefix") is not True
    ):
        raise ComparisonError("native full-prefix trace changed")
    prefill = _trace_row(row.get("native_prefix_trace"), label="native_prefix_trace")
    if (
        prefill.get("model_id") != alias
        or prefill.get("purpose") != "native_prefix"
        or prefill.get("input_tokens") != prefix_tokens
        or prefill.get("input_ids_sha256") != _canonical([prefix_ids])
        or prefill.get("cache_present") is not False
        or prefill.get("cache_seq_length") != 0
        or prefill.get("prefix_tokens_forwarded") != prefix_tokens
        or prefill.get("used_native_prefix") is not True
        or prefill.get("generated_native_prefix") is not True
    ):
        raise ComparisonError("native prefix trace changed")
    return target_ids, suffix_ids


def _metrics(value: Any, *, native_nll: float, target_ids: list[int], label: str) -> dict[str, float]:
    required = {
        "native_nll",
        "arm_nll",
        "nll_delta",
        "kl_native_to_arm",
        "scored_tokens",
        "vocab_size",
        "target_ids_sha256",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ComparisonError(f"{label} metric fields changed")
    measured_native = _finite(value["native_nll"], label=f"{label}.native_nll")
    arm_nll = _finite(value["arm_nll"], label=f"{label}.arm_nll")
    delta = _finite(value["nll_delta"], label=f"{label}.nll_delta")
    kl = _finite(value["kl_native_to_arm"], label=f"{label}.kl")
    if (
        abs(measured_native - native_nll) > 1e-6
        or abs(delta - (arm_nll - native_nll)) > 1e-5
        or value["scored_tokens"] != 64
        or isinstance(value["vocab_size"], bool)
        or not isinstance(value["vocab_size"], int)
        or value["vocab_size"] <= max(target_ids)
        or value["target_ids_sha256"] != _canonical([target_ids])
    ):
        raise ComparisonError(f"{label} metric arithmetic or token binding changed")
    return {"native_nll": measured_native, "arm_nll": arm_nll, "nll_delta": delta, "kl": kl}


def _cached_trace(
    arm: dict[str, Any], alias: str, purpose: str, prefix_tokens: int, suffix_ids: list[int], target_ids: list[int]
) -> None:
    trace = _trace_row(arm.get("trace"), label=f"{purpose}.trace")
    if (
        trace.get("model_id") != alias
        or trace.get("purpose") != purpose
        or trace.get("input_tokens") != 64
        or trace.get("input_ids_sha256") != _canonical([suffix_ids])
        or trace.get("cache_present") is not True
        or trace.get("cache_seq_length") != prefix_tokens
        or trace.get("prefix_tokens_forwarded") != 0
        or trace.get("used_native_prefix") is not False
        or trace.get("generated_native_prefix") is not False
    ):
        raise ComparisonError(f"{purpose} suffix-only trace changed")
    proof = arm.get("suffix_only_proof")
    if purpose == "native_cached":
        if proof is not None:
            raise ComparisonError("native_cached unexpectedly has mapped suffix proof")
        return
    if (
        not isinstance(proof, dict)
        or proof.get("execution_kind") != "cached_suffix"
        or proof.get("prefix_tokens") != prefix_tokens
        or proof.get("cache_tokens_consumed") != prefix_tokens
        or proof.get("input_tokens") != 64
        or proof.get("consumed_input_ids") != suffix_ids
        or proof.get("input_ids_sha256") != _canonical([suffix_ids])
        or proof.get("target_ids") != target_ids
        or proof.get("target_ids_sha256") != _canonical([target_ids])
        or proof.get("scored_tokens") != 64
    ):
        raise ComparisonError(f"{purpose} suffix-only proof changed")


def _validate_row(
    row: Any,
    case: dict[str, Any],
    alias: str,
    host: str,
    captures: dict[str, Any] | None,
    wrong_evidence: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ComparisonError("measurement row must be an object")
    expected = case["render_checks"][alias]
    if (
        row.get("case_id") != case["id"]
        or row.get("article_sha256") != case["article_sha256"]
        or row.get("prefix_bucket") != case["prefix_bucket"]
        or row.get("model") != alias
        or row.get("prefix_tokens") != expected["prefix_ids"]["count"]
        or row.get("scored_tokens") != 64
        or row.get("quality_certified") is not False
    ):
        raise ComparisonError(f"{host}/{alias}/{case['id']} row identity changed")
    target_ids, suffix_ids = _validate_native_evidence(row, expected, alias)
    native_nll = _finite(row.get("native_nll"), label="row.native_nll")
    native_argmax = row.get("native_argmax")
    if (
        not isinstance(native_argmax, list)
        or len(native_argmax) != 1
        or not isinstance(native_argmax[0], list)
        or len(native_argmax[0]) != 64
        or any(not isinstance(token, int) or isinstance(token, bool) for token in native_argmax[0])
    ):
        raise ComparisonError("native argmax inventory changed")
    observed_arms = row.get("arms")
    wanted = ARMS if host == "gh200" else ["native_cached"]
    if not isinstance(observed_arms, dict) or set(observed_arms) != set(wanted):
        raise ComparisonError(f"{host}/{alias} arm inventory changed")
    parsed: dict[str, dict[str, float]] = {}
    for arm_name in wanted:
        arm = observed_arms[arm_name]
        if not isinstance(arm, dict):
            raise ComparisonError(f"{arm_name} row is invalid")
        parsed[arm_name] = _metrics(
            arm.get("metrics"), native_nll=native_nll, target_ids=target_ids, label=arm_name
        )
        _cached_trace(arm, alias, arm_name, row["prefix_tokens"], suffix_ids, target_ids)
        if arm_name == "native_cached":
            parity = arm.get("parity")
            if (
                not isinstance(parity, dict)
                or parity.get("passed") is not True
                or parity.get("exact_argmax") is not True
                or abs(_finite(parity.get("maximum_abs_nll_delta"), label="parity.nll")) > 1e-4
                or abs(_finite(parity.get("kl"), label="parity.kl")) > 1e-5
                or _finite(parity.get("maximum_abs_logit_delta"), label="parity.logit") < 0
            ):
                raise ComparisonError("native cache parity failed")
        else:
            if arm.get("alignment_and_adapter_frozen") is not True:
                raise ComparisonError(f"{arm_name} lacks frozen adapter proof")
            _finite(arm.get("map_and_cache_seconds"), label=f"{arm_name}.seconds")
            control = arm.get("control")
            if not isinstance(control, dict) or captures is None:
                raise ComparisonError(f"{arm_name} control evidence is missing")
            correct_capture = captures[case["id"]]
            if arm_name != "shuffled_source" and (
                control.get("source_case_id") != case["id"]
                or control.get("source_file") != correct_capture["file"]
            ):
                raise ComparisonError(f"{arm_name} correct-source binding changed")
            if arm_name == "physical_source_zero" and (
                control.get("control") != "physical_pre_adapter_source_zero"
                or control.get("nonzero_values") != 0
                or control.get("applied_before_adapter") is not True
                or control.get("dtype") != "float32"
                or control.get("input_mutated") is not False
            ):
                raise ComparisonError("physical source-zero proof changed")
            if arm_name == "shuffled_source":
                evidence = wrong_evidence[case["id"]]
                donor = evidence["donor_case_id"]
                if (
                    control.get("control") != "mismatched_shuffled_source"
                    or control.get("source_case_id") != donor
                    or control.get("source_file") != captures[donor]["file"]
                    or control.get("binding") != evidence
                    or control.get("target_source_tokens") != correct_capture["shape"][1]
                    or control.get("source_tokens") != captures[donor]["shape"][1]
                    or control.get("alignment_geometry")
                    != "correct-source geometry after donor token-axis resampling"
                    or control.get("input_mutated") is not False
                ):
                    raise ComparisonError("shuffled-source proof changed")
    return {
        "case_id": case["id"],
        "bucket": case["prefix_bucket"],
        "prefix_tokens": row["prefix_tokens"],
        "target_ids": target_ids,
        "target_ids_sha256": row["target_ids_sha256"],
        "native_argmax": native_argmax,
        "native_nll": native_nll,
        "native_logits_sha256": row.get("native_logits_sha256"),
        "arms": parsed,
    }


def _exit_receipt(root: Path, protocol_sha256: str) -> dict[str, Any] | None:
    path = root.with_suffix(".exit.json")
    if not path.exists():
        return None
    value = _json(path)
    if (
        not isinstance(value, dict)
        or value.get("returncode") != 0
        or value.get("error") is not None
        or value.get("driver_running") is not False
        or value.get("protocol_sha256") != protocol_sha256
        or value.get("quality_certified") is not False
    ):
        raise ComparisonError(f"launcher exit receipt failed: {path}")
    return _binding(path)


def _host(
    root: Path, host: str, protocol: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    if not root.is_dir() or (root / "FAILED.json").exists():
        raise ComparisonError(f"{host} run root is missing or failed")
    wanted_top = {
        "RUN.json",
        "runtime-controls.json",
        "resource-observations.jsonl",
        "result.json",
        "DONE.json",
        *ALIASES[host],
    }
    if host == "gh200":
        wanted_top.add("source")
    if {path.name for path in root.iterdir()} != wanted_top:
        raise ComparisonError(f"{host} top-level artifact inventory changed")
    result_path, done_path = root / "result.json", root / "DONE.json"
    result, done, run = _json(result_path), _json(done_path), _json(root / "RUN.json")
    protocol_sha = PROTOCOL_SHA256[host]
    if (
        result.get("worker_id") != host
        or result.get("protocol_sha256") != protocol_sha
        or result.get("training_performed") is not False
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or set(result.get("models", {})) != set(ALIASES[host])
        or done.get("result_sha256") != _sha256(result_path)
        or done.get("quality_certified") is not False
        or run.get("protocol_sha256") != protocol_sha
        or (root / "FAILED.json").exists()
    ):
        raise ComparisonError(f"{host} result/DONE/RUN lifecycle changed")

    cases = payload["cases"]
    wrong_evidence = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    captures: dict[str, Any] | None = None
    source_evidence: dict[str, Any] | None = None
    if host == "gh200":
        source = root / "source"
        source_before = _manifest(source / "parameter-before.json", label="source before")
        source_after = _manifest(source / "parameter-after.json", label="source after")
        if source_before != source_after:
            raise ComparisonError("source model changed")
        _cleanup(source / "cleanup.json", label="source")
        captures_value = _json(source / "captures.json")
        if (
            not isinstance(captures_value, dict)
            or len(captures_value) != 32
            or set(captures_value) != {row["id"] for row in cases}
        ):
            raise ComparisonError("source capture inventory changed")
        captures = captures_value
        for case in cases:
            capture = captures[case["id"]]
            expected_prefix = case["render_checks"]["qwen3"]["prefix_ids"]
            if (
                capture.get("article_sha256") != case["article_sha256"]
                or capture.get("shape", [None, None])[1] != expected_prefix["count"]
                or capture.get("prefill_proof", {}).get("resulting_cache_tokens")
                != expected_prefix["count"]
                or capture.get("prefill_proof", {}).get("input_ids_sha256")
                != _canonical([capture["prefill_proof"].get("consumed_input_ids")])
                or _canonical(capture["prefill_proof"].get("consumed_input_ids"))
                != expected_prefix["sha256"]
            ):
                raise ComparisonError("source capture prefix proof changed")
        source_evidence = {
            "captures": _binding(source / "captures.json"),
            "parameter_manifest_sha256": source_before["manifest_sha256"],
            "cleanup": _binding(source / "cleanup.json"),
        }

    models: dict[str, Any] = {}
    for alias in ALIASES[host]:
        model_dir = root / alias
        before = _manifest(model_dir / "parameter-before.json", label=f"{host}/{alias} before")
        after = _manifest(model_dir / "parameter-after.json", label=f"{host}/{alias} after")
        if before != after:
            raise ComparisonError(f"{host}/{alias} frozen model changed")
        _cleanup(model_dir / "cleanup.json", label=f"{host}/{alias}")
        model_result = result["models"][alias]
        if (
            not isinstance(model_result, dict)
            or model_result.get("rows") != 32
            or model_result.get("frozen") is not True
            or model_result.get("quality_certified") is not False
        ):
            raise ComparisonError(f"{host}/{alias} model result changed")
        measurements_path = model_dir / "measurements.jsonl"
        measurement_binding = _local_binding(
            model_result.get("measurements"), measurements_path, label=f"{host}/{alias} measurements"
        )
        try:
            rows = [json.loads(line) for line in measurements_path.read_text().splitlines()]
        except json.JSONDecodeError as error:
            raise ComparisonError(f"{host}/{alias} measurements are invalid JSONL") from error
        if len(rows) != 32 or [row.get("case_id") for row in rows] != [case["id"] for case in cases]:
            raise ComparisonError(f"{host}/{alias} case inventory changed")
        parsed = [
            _validate_row(row, case, alias, host, captures, wrong_evidence)
            for row, case in zip(rows, cases, strict=True)
        ]
        model_record: dict[str, Any] = {
            "rows": parsed,
            "measurements": measurement_binding,
            "parameter_before": _binding(model_dir / "parameter-before.json"),
            "parameter_after": _binding(model_dir / "parameter-after.json"),
            "parameter_manifest_sha256": before["manifest_sha256"],
            "cleanup": _binding(model_dir / "cleanup.json"),
        }
        if host == "gh200" and alias == "phi3":
            adapter_before = _json(model_dir / "adapter-before.json")
            adapter_after = _json(model_dir / "adapter-after.json")
            if adapter_before != adapter_after or not isinstance(adapter_before, list) or len(adapter_before) != 2:
                raise ComparisonError("trained/untrained adapter manifests changed")
            for index, manifest in enumerate(adapter_before):
                body = dict(manifest)
                observed = body.pop("manifest_sha256", None)
                if manifest.get("finite") is not True or observed != _canonical(body):
                    raise ComparisonError(f"adapter {index} manifest is invalid")
            untrained = _json(model_dir / "untrained-control.json")
            if (
                untrained.get("control") != "frozen_untrained_mapper"
                or untrained.get("endpoint_parameters_copied") is not False
                or untrained.get("buffer_storage_aliased") is not False
                or untrained.get("parameter_storage_aliased") is not False
                or untrained.get("training") is not False
                or untrained.get("all_parameters_frozen") is not True
                or untrained.get("seed") != 2026093004
            ):
                raise ComparisonError("untrained mapper control changed")
            model_record["adapter_before"] = _binding(model_dir / "adapter-before.json")
            model_record["adapter_after"] = _binding(model_dir / "adapter-after.json")
            model_record["untrained_control"] = _binding(model_dir / "untrained-control.json")
        models[alias] = model_record
    return {
        "models": models,
        "result": _binding(result_path),
        "done": _binding(done_path),
        "run": _binding(root / "RUN.json"),
        "outer_exit": _exit_receipt(root, protocol_sha),
        "source": source_evidence,
    }


def _bucket_statistics(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    statistics: dict[str, Any] = {}
    failed: list[str] = []
    for bucket in BUCKETS:
        selected = [row for row in rows if row["bucket"] == bucket]
        if len(selected) != 16:
            raise ComparisonError(f"bucket {bucket} denominator changed")
        arms: dict[str, Any] = {}
        for arm in ARMS:
            arms[arm] = {
                "mean_nll_delta": fmean(row["arms"][arm]["nll_delta"] for row in selected),
                "mean_kl_native_to_arm": fmean(row["arms"][arm]["kl"] for row in selected),
            }
        mapped = arms["mapped_correct_source"]
        fidelity_nll = mapped["mean_nll_delta"] <= 0.02
        fidelity_kl = mapped["mean_kl_native_to_arm"] <= 0.02
        controls: dict[str, Any] = {}
        for arm in ("physical_source_zero", "shuffled_source", "frozen_untrained_mapper"):
            nll_advantage = fmean(
                row["arms"][arm]["arm_nll"]
                - row["arms"]["mapped_correct_source"]["arm_nll"]
                for row in selected
            )
            kl_advantage = arms[arm]["mean_kl_native_to_arm"] - mapped["mean_kl_native_to_arm"]
            passed = nll_advantage > 0 and kl_advantage > 0
            controls[arm] = {
                "mean_control_minus_mapped_nll": nll_advantage,
                "mean_control_minus_mapped_kl": kl_advantage,
                "passed": passed,
            }
            if not passed:
                failed.append(f"{bucket}:mapped_better_than_{arm}")
        if not fidelity_nll:
            failed.append(f"{bucket}:mapped_nll_delta")
        if not fidelity_kl:
            failed.append(f"{bucket}:mapped_kl")
        statistics[bucket] = {
            "cases": 16,
            "arms": arms,
            "fidelity": {
                "mapped_nll_delta_at_most_0_02": fidelity_nll,
                "mapped_kl_at_most_0_02": fidelity_kl,
            },
            "source_dependence": controls,
        }
    return statistics, failed


def compare(gh_root: Path, h100_root: Path) -> dict[str, Any]:
    protocols, payload = _load_frozen_inputs()
    gh = _host(gh_root, "gh200", protocols["gh200"], payload)
    h100 = _host(h100_root, "h100", protocols["h100"], payload)
    gh_phi = gh["models"]["phi3"]
    h_phi = h100["models"]["phi3"]
    if gh_phi["parameter_manifest_sha256"] != h_phi["parameter_manifest_sha256"]:
        raise ComparisonError("cross-host Phi parameter manifests differ")
    maximum_nll_difference = 0.0
    identical_native_logits = 0
    for gh_row, h_row in zip(gh_phi["rows"], h_phi["rows"], strict=True):
        if (
            gh_row["case_id"] != h_row["case_id"]
            or gh_row["prefix_tokens"] != h_row["prefix_tokens"]
            or gh_row["target_ids"] != h_row["target_ids"]
            or gh_row["target_ids_sha256"] != h_row["target_ids_sha256"]
            or gh_row["native_argmax"] != h_row["native_argmax"]
        ):
            raise ComparisonError("cross-host Phi token or argmax evidence differs")
        maximum_nll_difference = max(
            maximum_nll_difference, abs(gh_row["native_nll"] - h_row["native_nll"])
        )
        identical_native_logits += gh_row["native_logits_sha256"] == h_row["native_logits_sha256"]
    if maximum_nll_difference > 0.001:
        raise ComparisonError("cross-host Phi NLL difference exceeds 0.001")
    statistics, failed = _bucket_statistics(gh_phi["rows"])
    supported = not failed
    return {
        "schema": SCHEMA,
        "classification": (
            "VALID_DIAGNOSTIC_SUPPORT" if supported else "VALID_DIAGNOSTIC_NOT_SUPPORTED"
        ),
        "execution_valid": True,
        "diagnostic_support": supported,
        "failed_checks": failed,
        "quality_certified": False,
        "promotion_allowed": False,
        "routes_promoted": 0,
        "training_performed": False,
        "scope": "small selection-exposed DEV mechanism diagnostic",
        "cohort_retired_from_fresh_or_heldout_use": True,
        "protocols": {
            host: {
                "path": str((HERE / "upload-v1" / f"protocol-{host}-v1.json").resolve()),
                "sha256": PROTOCOL_SHA256[host],
            }
            for host in ("gh200", "h100")
        },
        "data": _binding(HERE / "cases-v1.json"),
        "plan": _binding(HERE / "PLAN.md"),
        "comparator": _binding(Path(__file__)),
        "hosts": {
            "gh200": {key: value for key, value in gh.items() if key != "models"},
            "h100": {key: value for key, value in h100.items() if key != "models"},
        },
        "model_measurements": {
            host: {
                alias: {
                    key: value
                    for key, value in record.items()
                    if key != "rows"
                }
                for alias, record in source["models"].items()
            }
            for host, source in (("gh200", gh), ("h100", h100))
        },
        "cross_host_phi": {
            "cases": 32,
            "identical_case_inventory": True,
            "identical_prefix_counts": True,
            "identical_target_ids": True,
            "identical_native_argmax": True,
            "identical_parameter_manifests": True,
            "maximum_abs_native_nll_difference": maximum_nll_difference,
            "maximum_allowed_nll_difference": 0.001,
            "identical_native_logit_hashes_descriptive_count": identical_native_logits,
            "passed": True,
        },
        "per_bucket": statistics,
        "descriptive_native_references": {
            alias: {
                bucket: {
                    "cases": 16,
                    "mean_native_nll": fmean(
                        row["native_nll"]
                        for row in h100["models"][alias]["rows"]
                        if row["bucket"] == bucket
                    ),
                }
                for bucket in BUCKETS
            }
            for alias in ("granite", "olmo2")
        },
    }


def _write(path: Path, value: dict[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise ComparisonError("comparison output must be new")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gh", type=Path, required=True)
    parser.add_argument("--h100", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.gh, args.h100)
    _write(args.output, result)
    print(json.dumps({"output": str(args.output), "classification": result["classification"]}))


if __name__ == "__main__":
    main()
