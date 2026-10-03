#!/usr/bin/env python3
"""Publish the complete frozen four-model native screening result."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
SCHEMA = "native-roster-main-comparison/v1"
ROSTER = ("granite", "olmo2", "phi3", "qwen3")
VARIANTS = ("original", "counterfactual")
HOST_ALIASES = {"gh200": ("qwen3", "phi3"), "h100": ("granite", "olmo2")}
PARITY_CHECKS = {
    "complete_inventory", "identical_gold_ids", "identical_render_input_ids",
    "identical_primary_and_accepted_eos", "identical_generated_ids",
    "identical_termination", "identical_teacher_argmax", "maximum_abs_nll_delta",
    "identical_parameter_manifest", "frozen_model_lineage",
}


class MainComparisonError(ValueError):
    """Completed native-roster evidence is absent, changed, or inconsistent."""


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise MainComparisonError(f"cannot import bound helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = _load("native_roster_parity_for_main", HERE / "parity_comparison.py")


def _phase_root(root: Path) -> tuple[Path, Path]:
    resolved = root.resolve()
    if (resolved / "DONE.json").is_file() and resolved.name == "evaluation-v1":
        return resolved, resolved.parent
    phase = resolved / "evaluation-v1"
    if (phase / "DONE.json").is_file():
        return phase, resolved
    raise MainComparisonError(f"retrieved evaluation-v1 directory is absent below {resolved}")


def _validate_protocol(path: Path, host: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        protocol, payload = P._validate_protocol(path, host)
    except P.ParityComparisonError as error:
        raise MainComparisonError(str(error)) from error
    evaluation = protocol.get("phases", {}).get("evaluation")
    if evaluation != {
        "aliases": list(ROSTER), "cases": 64, "directions": 128,
        "maximum_forwards": 1152,
    }:
        raise MainComparisonError(f"{host} evaluation inventory changed")
    return protocol, payload


def _expected_inventory(
    payload: Mapping[str, Any],
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], dict[str, Any]]]:
    wrappers = payload.get("cases")
    if not isinstance(wrappers, list) or len(wrappers) != 64:
        raise MainComparisonError("bound main case inventory changed")
    keys: list[tuple[str, str]] = []
    identities: dict[tuple[str, str], dict[str, Any]] = {}
    seen: set[str] = set()
    for wrapper in wrappers:
        if not isinstance(wrapper, Mapping) or set(wrapper) != {
            "case_id", "split", "category", "record_count", "case",
        }:
            raise MainComparisonError("main case wrapper changed")
        case_id = wrapper.get("case_id")
        case = wrapper.get("case")
        if (
            not isinstance(case_id, str)
            or case_id in seen
            or wrapper.get("split") not in {"optimization", "one_use_internal_validation"}
            or not isinstance(case, Mapping)
            or case.get("id") != case_id
        ):
            raise MainComparisonError("main case identity changed")
        seen.add(case_id)
        for variant in VARIANTS:
            key = (case_id, variant)
            keys.append(key)
            identities[key] = {
                "case_id": case_id,
                "split": wrapper["split"],
                "category": wrapper["category"],
                "record_count": wrapper["record_count"],
                "variant": variant,
            }
    return keys, identities


def _validate_roster_manifest(record: Any, protocol_path: Path) -> dict[str, dict[str, str]]:
    try:
        path = P._resolve_protocol_input(record, protocol_path)
    except P.ParityComparisonError as error:
        raise MainComparisonError(str(error)) from error
    manifest = P._read_object(path)
    models = manifest.get("models")
    if manifest.get("schema") != "four-model-mesh/v1" or not isinstance(models, Mapping):
        raise MainComparisonError("frozen roster manifest changed")
    result: dict[str, dict[str, str]] = {}
    for alias in ROSTER:
        spec = models.get(alias)
        artifact = spec.get("artifact_manifest") if isinstance(spec, Mapping) else None
        if (
            not isinstance(spec, Mapping)
            or not isinstance(spec.get("identity"), str)
            or not spec["identity"]
            or not isinstance(spec.get("model_type"), str)
            or not isinstance(artifact, Mapping)
            or set(artifact) != {
                "schema_version", "identity", "model_type", "files", "total_bytes",
                "manifest_sha256",
            }
            or artifact.get("schema_version") != "mesh-model-artifacts/v1"
            or artifact.get("identity") != spec["identity"]
            or artifact.get("model_type") != spec["model_type"]
        ):
            raise MainComparisonError(f"frozen {alias} manifest identity changed")
        body = dict(artifact)
        claimed = body.pop("manifest_sha256", None)
        files = artifact.get("files")
        if (
            not isinstance(claimed, str)
            or len(claimed) != 64
            or P.canonical_sha256(body) != claimed
            or not isinstance(files, list)
            or not files
        ):
            raise MainComparisonError(f"frozen {alias} artifact manifest digest changed")
        total = 0
        paths: set[str] = set()
        for item in files:
            if not isinstance(item, Mapping) or set(item) != {"path", "bytes", "sha256"}:
                raise MainComparisonError(f"frozen {alias} artifact binding changed")
            relative = Path(str(item["path"]))
            size = item["bytes"]
            digest = item["sha256"]
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or relative.as_posix() in paths
                or isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
                or not isinstance(digest, str)
                or len(digest) != 64
            ):
                raise MainComparisonError(f"frozen {alias} artifact inventory changed")
            paths.add(relative.as_posix())
            total += size
        if total != artifact.get("total_bytes"):
            raise MainComparisonError(f"frozen {alias} artifact byte inventory changed")
        result[alias] = {
            "identity": spec["identity"],
            "artifact_manifest_sha256": claimed,
        }
    return result


def _validate_rows(
    path: Path,
    alias: str,
    expected: Sequence[tuple[str, str]],
    identities: Mapping[tuple[str, str], Mapping[str, Any]],
    render: Mapping[str, Any],
) -> list[dict[str, Any]]:
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise MainComparisonError("cannot read main measurements") from error
    if len(lines) != len(expected):
        raise MainComparisonError(f"{alias} direction count changed")
    rows: list[dict[str, Any]] = []
    observed: set[tuple[str, str]] = set()
    observed_order: list[tuple[str, str]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise MainComparisonError(f"{alias} measurement is not JSON") from error
        if not isinstance(row, dict):
            raise MainComparisonError(f"{alias} measurement is not an object")
        case_id = row.get("case_id")
        variant = row.get("variant")
        if not isinstance(case_id, str) or not isinstance(variant, str):
            raise MainComparisonError(f"{alias} measurement identity changed")
        key = (case_id, variant)
        if (
            key in observed
            or key not in identities
            or row.get("model_id") != alias
            or any(row.get(name) != value for name, value in identities[key].items())
        ):
            raise MainComparisonError(f"{alias} measurement differs from frozen inventory")
        observed.add(key)
        observed_order.append(key)
        nll = row.get("teacher_nll")
        if (
            isinstance(nll, bool)
            or not isinstance(nll, (int, float))
            or not math.isfinite(float(nll))
        ):
            raise MainComparisonError(f"{alias} teacher NLL is nonfinite")
        for name in (
            "gold_ids", "teacher_argmax_ids", "generated_tokens",
            "generated_token_ids_including_stop", "accepted_eos_ids",
        ):
            values = row.get(name)
            if not isinstance(values, list) or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in values
            ):
                raise MainComparisonError(f"{alias} {name} changed")
        primary = row.get("primary_eos_id")
        stop = row.get("stop_token_id")
        if isinstance(primary, bool) or not isinstance(primary, int) or primary < 0:
            raise MainComparisonError(f"{alias} primary EOS changed")
        if stop is not None and (
            isinstance(stop, bool) or not isinstance(stop, int) or stop < 0
        ):
            raise MainComparisonError(f"{alias} stop token changed")
        if not all(isinstance(row.get(name), bool) for name in (
            "teacher_exact_eos", "greedy_exact_answer", "terminated",
            "greedy_primary_eos", "exact_eos",
        )):
            raise MainComparisonError(f"{alias} native gate fields changed")
        if row["exact_eos"] is not (
            row["teacher_exact_eos"]
            and row["greedy_exact_answer"]
            and row["terminated"]
            and row["greedy_primary_eos"]
        ):
            raise MainComparisonError(f"{alias} exact-EOS arithmetic changed")
        if (
            not row["gold_ids"]
            or row["gold_ids"][-1] != primary
            or primary not in row["accepted_eos_ids"]
            or (row["terminated"] and (
                stop not in row["accepted_eos_ids"]
                or row["generated_token_ids_including_stop"]
                != [*row["generated_tokens"], stop]
            ))
            or (not row["terminated"] and (
                stop is not None
                or row["generated_token_ids_including_stop"] != row["generated_tokens"]
            ))
            or len(row["teacher_argmax_ids"]) != len(row["gold_ids"])
        ):
            raise MainComparisonError(f"{alias} token or stop evidence is inconsistent")
        geometry = row.get("render_geometry")
        rendered_case = render.get(case_id)
        rendered_variant = (
            rendered_case.get(variant) if isinstance(rendered_case, Mapping) else None
        )
        if not isinstance(geometry, Mapping) or not isinstance(rendered_variant, Mapping):
            raise MainComparisonError(f"{alias} render evidence changed")
        geometry_names = (
            "prefix_tokens", "prefix_ids_sha256", "suffix_tokens", "suffix_ids_sha256",
            "gold_tokens_including_eos", "gold_ids_sha256",
        )
        if (
            any(rendered_variant.get(name) != geometry.get(name) for name in geometry_names)
            or rendered_variant.get("primary_eos_id") != primary
            or rendered_variant.get("accepted_eos_ids") != row["accepted_eos_ids"]
        ):
            raise MainComparisonError(f"{alias} measurement differs from render preflight")
        rows.append(row)
    if observed_order != list(expected):
        raise MainComparisonError(f"{alias} measurement order changed")
    return rows


def _validate_parameters(before_path: Path, after_path: Path, model: Mapping[str, Any]) -> None:
    before = P._read_object(before_path)
    after = P._read_object(after_path)
    if before != after or before.get("finite") is not True:
        raise MainComparisonError("frozen recipient parameters changed or are nonfinite")
    digest = before.get("manifest_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or model.get("parameter_manifest_sha256") != digest
    ):
        raise MainComparisonError("recipient parameter manifest binding changed")


def _validate_parity_gate(
    gate: Any, protocol: Mapping[str, Any], protocol_path: Path,
) -> dict[str, Any]:
    if not isinstance(gate, dict):
        raise MainComparisonError("evaluation omitted its parity prerequisite")
    checks = gate.get("checks")
    details = gate.get("details")
    if (
        gate.get("schema") != P.SCHEMA
        or gate.get("passed") is not True
        or gate.get("quality_certified") is not False
        or gate.get("promotion_allowed") is not False
        or gate.get("training_performed") is not False
        or P.file_sha256(protocol_path) not in gate.get("protocol_sha256s", [])
        or gate.get("data_sha256") != protocol["data"]["sha256"]
        or gate.get("manifest_sha256") != protocol["manifest"]["sha256"]
        or gate.get("comparator_sha256") != protocol.get("parity_comparator", {}).get("sha256")
        or gate.get("criteria") != protocol["parity_gate"]
        or set(gate.get("hosts", {})) != {"gh200", "h100"}
        or not isinstance(checks, Mapping)
        or set(checks) != PARITY_CHECKS
        or not all(value is True for value in checks.values())
        or gate.get("failed_checks") != []
        or not isinstance(details, Mapping)
        or details.get("all_checks_passed") is not True
    ):
        raise MainComparisonError("evaluation parity prerequisite changed")
    return gate


def _load_host(
    host: str,
    root: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    expected: Sequence[tuple[str, str]],
    identities: Mapping[tuple[str, str], Mapping[str, Any]],
    roster_lineage: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    phase, local_worker_root = _phase_root(root)
    if (phase / "FAILED.json").exists():
        raise MainComparisonError(f"{host} has coexisting failure evidence")
    run = P._read_object(phase / "RUN.json")
    done = P._read_object(phase / "DONE.json")
    exited = P._read_object(phase.with_suffix(".exit.json"))
    result_path = phase / "result.json"
    result = P._read_object(result_path)
    protocol_sha = P.file_sha256(protocol_path)
    if (
        run.get("phase") != "evaluation"
        or run.get("protocol_sha256") != protocol_sha
        or done.get("pid") != run.get("pid")
        or done.get("result_sha256") != P.file_sha256(result_path)
        or done.get("quality_certified") is not False
        or exited.get("pid") != run.get("pid")
        or exited.get("returncode") != 0
        or exited.get("error") is not None
        or exited.get("driver_running") is not False
        or exited.get("protocol_sha256") != protocol_sha
        or exited.get("quality_certified") is not False
    ):
        raise MainComparisonError(f"{host} lifecycle evidence changed")
    aliases = HOST_ALIASES[host]
    if (
        result.get("schema") != P.WORKER_SCHEMA
        or result.get("phase") != "evaluation"
        or result.get("worker_id") != host
        or result.get("protocol_sha256") != protocol_sha
        or set(result.get("models", {})) != set(aliases)
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or result.get("training_performed") is not False
    ):
        raise MainComparisonError(f"{host} worker result changed")
    resources = result.get("resources_final")
    if (
        not isinstance(resources, Mapping)
        or isinstance(resources.get("own_bytes"), bool)
        or not isinstance(resources.get("own_bytes"), int)
        or resources["own_bytes"] < 0
    ):
        raise MainComparisonError(f"{host} final resource evidence changed")
    parity_gate = _validate_parity_gate(result.get("parity_gate"), protocol, protocol_path)
    host_rows: list[dict[str, Any]] = []
    model_evidence: dict[str, Any] = {}
    for alias in aliases:
        try:
            model_path = P._resolve_remote_binding(
                result["models"][alias],
                remote_worker_root=str(protocol["output_root"]),
                local_worker_root=local_worker_root,
            )
        except P.ParityComparisonError as error:
            raise MainComparisonError(str(error)) from error
        model = P._read_object(model_path)
        if (
            model.get("schema") != P.MODEL_SCHEMA
            or model.get("phase") != "evaluation"
            or model.get("alias") != alias
            or model.get("model_identity") != roster_lineage[alias]["identity"]
            or model.get("cases") != 64
            or model.get("directions") != 128
            or isinstance(model.get("forward_count"), bool)
            or not isinstance(model.get("forward_count"), int)
            or not 128 <= model["forward_count"] <= 1152
            or model.get("recipient_unchanged") is not True
            or model.get("adapter_loaded") is not False
            or model.get("source_model_loaded") is not False
            or model.get("training_performed") is not False
            or model.get("quality_certified") is not False
            or model.get("promotion_allowed") is not False
            or model.get("final_cleanup") != {
                "allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True,
            }
        ):
            raise MainComparisonError(f"{alias} model result changed")
        try:
            resolved = {
                name: P._resolve_remote_binding(
                    model.get(name),
                    remote_worker_root=str(protocol["output_root"]),
                    local_worker_root=local_worker_root,
                )
                for name in (
                    "render_preflight", "parameter_before", "parameter_after", "measurements",
                )
            }
        except P.ParityComparisonError as error:
            raise MainComparisonError(str(error)) from error
        render = P._read_object(resolved["render_preflight"])
        if set(render) != {case_id for case_id, _ in expected}:
            raise MainComparisonError(f"{alias} render-preflight inventory changed")
        _validate_parameters(resolved["parameter_before"], resolved["parameter_after"], model)
        rows = _validate_rows(
            resolved["measurements"], alias, expected, identities, render
        )
        host_rows.extend(rows)
        model_evidence[alias] = {
            "result_sha256": P.file_sha256(model_path),
            "measurements_sha256": P.file_sha256(resolved["measurements"]),
            "render_preflight_sha256": P.file_sha256(resolved["render_preflight"]),
            "parameter_manifest_sha256": model["parameter_manifest_sha256"],
            "model_identity": model["model_identity"],
            "artifact_manifest_sha256": roster_lineage[alias]["artifact_manifest_sha256"],
            "directions": 128,
            "forward_count": model["forward_count"],
            "strict_zero_cleanup": True,
            "recipient_unchanged": True,
        }
    evidence = {
        "protocol_sha256": protocol_sha,
        "result_sha256": P.file_sha256(result_path),
        "returncode": 0,
        "models": model_evidence,
        "directions": len(host_rows),
    }
    return evidence, host_rows, parity_gate


def compare_main(
    gh_root: Path,
    h100_root: Path,
    gh_protocol_path: Path,
    h100_protocol_path: Path,
) -> dict[str, Any]:
    gh_protocol, gh_payload = _validate_protocol(gh_protocol_path, "gh200")
    h100_protocol, h100_payload = _validate_protocol(h100_protocol_path, "h100")
    if (
        gh_protocol["data"] != h100_protocol["data"]
        or gh_payload != h100_payload
        or gh_protocol.get("manifest") != h100_protocol.get("manifest")
    ):
        raise MainComparisonError("hosts do not bind the same frozen main data")
    roster_lineage = _validate_roster_manifest(gh_protocol["manifest"], gh_protocol_path)
    expected, identities = _expected_inventory(gh_payload)
    gh_evidence, gh_rows, gh_gate = _load_host(
        "gh200", gh_root, gh_protocol_path, gh_protocol, expected, identities, roster_lineage
    )
    h100_evidence, h100_rows, h100_gate = _load_host(
        "h100", h100_root, h100_protocol_path, h100_protocol, expected, identities,
        roster_lineage,
    )
    if gh_gate != h100_gate:
        raise MainComparisonError("workers used different parity prerequisites")
    prepare_record = gh_protocol.get("code", {}).get("prepare")
    if prepare_record != h100_protocol.get("code", {}).get("prepare"):
        raise MainComparisonError("workers bind different preparation code")
    try:
        prepare_path = P._resolve_protocol_input(prepare_record, gh_protocol_path)
    except P.ParityComparisonError as error:
        raise MainComparisonError(str(error)) from error
    prepare = _load("native_roster_prepare_for_main", prepare_path)
    rows = [*gh_rows, *h100_rows]
    try:
        summary = prepare.summarize_rows(gh_payload, rows)
    except (TypeError, ValueError) as error:
        raise MainComparisonError("bound native summary rejected completed rows") from error
    if (
        summary.get("rows") != 512
        or summary.get("complete_inventory") is not True
        or summary.get("quality_certified") is not False
        or summary.get("training_authorized") is not False
        or summary.get("posthoc_rows_dropped") != 0
    ):
        raise MainComparisonError("bound native summary contract changed")
    return {
        "schema": SCHEMA,
        "complete": True,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "training_authorized": False,
        "comparator_sha256": P.file_sha256(Path(__file__)),
        "protocol_sha256s": [
            P.file_sha256(gh_protocol_path), P.file_sha256(h100_protocol_path),
        ],
        "data_sha256": gh_protocol["data"]["sha256"],
        "manifest_sha256": gh_protocol["manifest"]["sha256"],
        "payload_sha256": gh_payload["payload_sha256"],
        "prepare_sha256": prepare_record["sha256"],
        "parity_comparator_sha256": gh_protocol["parity_comparator"]["sha256"],
        "parity_prerequisite": {
            "schema": gh_gate["schema"],
            "passed": True,
            "receipt_sha256": P.canonical_sha256(gh_gate),
        },
        "predeclared_native_gate": gh_payload["native_gate"],
        "predeclared_recipient_priority": gh_payload["recipient_priority"],
        "hosts": {"gh200": gh_evidence, "h100": h100_evidence},
        "model_lineage": roster_lineage,
        "summary": summary,
        "data_exposure": {
            "optimization_split": "selection_exposed_development",
            "one_use_internal_validation_split": "selection_exposed_development_retired",
            "both_main_splits_are_selection_exposed_development": True,
            "one_use_internal_validation_retired_from_training": True,
            "posthoc_case_removal_allowed": False,
        },
    }


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists() or not path.parent.is_dir():
        raise MainComparisonError("comparison output must be a new file in an existing directory")
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gh-root", type=Path, required=True)
    parser.add_argument("--h100-root", type=Path, required=True)
    parser.add_argument("--gh-protocol", type=Path, required=True)
    parser.add_argument("--h100-protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_main(
        args.gh_root, args.h100_root, args.gh_protocol, args.h100_protocol
    )
    _write_new(args.output, result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "sha256": P.file_sha256(args.output),
        "complete": True,
        "bridge_training_eligible": result["summary"]["bridge_training_eligible"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
