#!/usr/bin/env python3
"""Verify two retrieved native Phi-3 parity runs and compare their outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence


SCHEMA = "native-roster-cross-host-parity/v1"
PROTOCOL_SCHEMA = "four-model-native-roster-runtime/v1"
WORKER_SCHEMA = "native-roster-worker-result/v1"
MODEL_SCHEMA = "four-model-native-roster-model-result/v1"
VARIANTS = ("original", "counterfactual")
HOSTS = ("gh200", "h100")
PHI_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
CRITERIA = {
    "maximum_abs_nll_delta": 0.001,
    "exact_generated_ids": True,
    "exact_termination": True,
    "exact_teacher_argmax": True,
}


class ParityComparisonError(ValueError):
    """Retrieved parity evidence is incomplete, changed, or internally inconsistent."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.is_symlink():
        raise ParityComparisonError(f"evidence file is absent or unsafe: {resolved}")
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": file_sha256(resolved),
    }


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ParityComparisonError(f"cannot read JSON evidence: {path}") from error
    if not isinstance(value, dict):
        raise ParityComparisonError(f"JSON evidence is not an object: {path}")
    return value


def _phase_root(root: Path) -> tuple[Path, Path]:
    resolved = root.resolve()
    if (resolved / "DONE.json").is_file() and resolved.name == "parity-v1":
        return resolved, resolved.parent
    phase = resolved / "parity-v1"
    if (phase / "DONE.json").is_file():
        return phase, resolved
    raise ParityComparisonError(f"retrieved parity-v1 directory is absent below {resolved}")


def _resolve_remote_binding(
    record: Any,
    *,
    remote_worker_root: str,
    local_worker_root: Path,
) -> Path:
    if not isinstance(record, Mapping) or set(record) != {"path", "bytes", "sha256"}:
        raise ParityComparisonError("physical file binding fields changed")
    remote = PurePosixPath(str(record["path"]))
    prefix = PurePosixPath(remote_worker_root)
    if not remote.is_absolute() or not prefix.is_absolute():
        raise ParityComparisonError("remote output binding is not absolute")
    try:
        relative = remote.relative_to(prefix)
    except ValueError as error:
        raise ParityComparisonError("remote output binding escapes its worker root") from error
    candidate = (local_worker_root / Path(*relative.parts)).resolve()
    if not candidate.is_relative_to(local_worker_root.resolve()):
        raise ParityComparisonError("translated output binding escapes retrieved evidence")
    actual = _binding(candidate)
    if actual["bytes"] != record["bytes"] or actual["sha256"] != record["sha256"]:
        raise ParityComparisonError(f"bound retrieved file changed: {candidate}")
    return candidate


def _resolve_protocol_input(record: Any, protocol_path: Path) -> Path:
    if not isinstance(record, Mapping) or set(record) != {"path", "bytes", "sha256"}:
        raise ParityComparisonError("protocol data binding fields changed")
    remote = PurePosixPath(str(record["path"]))
    if not remote.is_absolute():
        raise ParityComparisonError("protocol data path is not absolute")
    candidates = [protocol_path.resolve().parent / remote.name, Path(__file__).resolve().parent / remote.name]
    matches = []
    for candidate in candidates:
        if candidate in matches or not candidate.is_file() or candidate.is_symlink():
            continue
        if candidate.stat().st_size == record["bytes"] and file_sha256(candidate) == record["sha256"]:
            matches.append(candidate)
    if not matches:
        raise ParityComparisonError("a local exact copy of the bound parity data is absent")
    return matches[0]


def _validate_phi_manifest(record: Any, protocol_path: Path) -> dict[str, Any]:
    path = _resolve_protocol_input(record, protocol_path)
    manifest = _read_object(path)
    models = manifest.get("models")
    spec = models.get("phi3") if isinstance(models, Mapping) else None
    artifact = spec.get("artifact_manifest") if isinstance(spec, Mapping) else None
    if (
        manifest.get("schema") != "four-model-mesh/v1"
        or not isinstance(spec, Mapping)
        or spec.get("identity") != PHI_IDENTITY
        or spec.get("repo") != "microsoft/Phi-3.5-mini-instruct"
        or spec.get("revision") != "2fe192450127e6a83f7441aef6e3ca586c338b77"
        or spec.get("model_type") != "phi3"
        or not isinstance(artifact, Mapping)
        or set(artifact) != {
            "schema_version", "identity", "model_type", "files", "total_bytes",
            "manifest_sha256",
        }
        or artifact.get("schema_version") != "mesh-model-artifacts/v1"
        or artifact.get("identity") != PHI_IDENTITY
        or artifact.get("model_type") != "phi3"
    ):
        raise ParityComparisonError("frozen Phi-3 manifest identity changed")
    body = dict(artifact)
    claimed = body.pop("manifest_sha256", None)
    files = artifact.get("files")
    if (
        not isinstance(claimed, str)
        or len(claimed) != 64
        or canonical_sha256(body) != claimed
        or not isinstance(files, list)
        or not files
    ):
        raise ParityComparisonError("frozen Phi-3 artifact manifest digest changed")
    paths: set[str] = set()
    total = 0
    for item in files:
        if not isinstance(item, Mapping) or set(item) != {"path", "bytes", "sha256"}:
            raise ParityComparisonError("frozen Phi-3 artifact file binding changed")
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
            raise ParityComparisonError("frozen Phi-3 artifact file inventory changed")
        paths.add(relative.as_posix())
        total += size
    if total != artifact.get("total_bytes"):
        raise ParityComparisonError("frozen Phi-3 artifact byte inventory changed")
    return {
        "identity": PHI_IDENTITY,
        "artifact_manifest_sha256": claimed,
        "protocol_manifest_sha256": record["sha256"],
    }


def _validate_protocol(path: Path, host: str) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = _read_object(path)
    expected_aliases = ["qwen3", "phi3"] if host == "gh200" else ["granite", "olmo2"]
    if (
        protocol.get("schema") != PROTOCOL_SCHEMA
        or protocol.get("worker_id") != host
        or protocol.get("models") != ["granite", "olmo2", "phi3", "qwen3"]
        or protocol.get("assigned_aliases") != expected_aliases
        or protocol.get("seed") != 2_026_093_003
        or protocol.get("checkpoint_load_dtype") != "float16"
        or protocol.get("execution_dtype") != "float32"
        or protocol.get("attention") != "eager"
        or protocol.get("maximum_prefix_tokens") != 1536
        or protocol.get("maximum_total_tokens") != 2048
        or protocol.get("parity_gate") != CRITERIA
        or protocol.get("quality_certified") is not False
        or protocol.get("training_authorized") is not False
        or protocol.get("promotion_allowed") is not False
    ):
        raise ParityComparisonError(f"{host} protocol contract changed")
    phase = protocol.get("phases", {}).get("parity")
    if phase != {"aliases": ["phi3"], "cases": 4, "directions": 8, "maximum_forwards": 72}:
        raise ParityComparisonError(f"{host} parity inventory changed")
    output_root = protocol.get("output_root")
    if not isinstance(output_root, str) or not PurePosixPath(output_root).is_absolute():
        raise ParityComparisonError(f"{host} output root changed")
    data_path = _resolve_protocol_input(protocol.get("data"), path)
    payload = _read_object(data_path)
    payload_body = dict(payload)
    claimed_payload_sha = payload_body.pop("payload_sha256", None)
    if (
        payload.get("schema") != "four-model-native-roster-preflight-data/v1"
        or claimed_payload_sha != canonical_sha256(payload_body)
        or payload.get("quality_certified") is not False
        or payload.get("training_authorized") is not False
    ):
        raise ParityComparisonError("bound parity data envelope changed")
    _validate_phi_manifest(protocol.get("manifest"), path)
    return protocol, payload


def _expected_inventory(
    payload: Mapping[str, Any],
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], dict[str, Any]]]:
    wrappers = payload.get("parity_cases")
    if not isinstance(wrappers, list) or len(wrappers) != 4:
        raise ParityComparisonError("bound parity cases changed")
    keys: list[tuple[str, str]] = []
    identities: dict[tuple[str, str], dict[str, Any]] = {}
    seen: set[str] = set()
    for wrapper in wrappers:
        if not isinstance(wrapper, Mapping) or set(wrapper) != {
            "case_id", "split", "category", "record_count", "case",
        }:
            raise ParityComparisonError("parity case wrapper changed")
        case_id = wrapper.get("case_id")
        case = wrapper.get("case")
        if (
            not isinstance(case_id, str)
            or case_id in seen
            or wrapper.get("split") != "parity"
            or not isinstance(case, Mapping)
            or case.get("id") != case_id
        ):
            raise ParityComparisonError("parity case identity changed")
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


def _read_rows(
    path: Path,
    expected: Sequence[tuple[str, str]],
    identities: Mapping[tuple[str, str], Mapping[str, Any]],
    render: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise ParityComparisonError("cannot read parity measurements") from error
    if len(lines) != len(expected):
        raise ParityComparisonError("parity direction count changed")
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ParityComparisonError("parity measurement is not JSON") from error
        if not isinstance(row, dict):
            raise ParityComparisonError("parity measurement is not an object")
        case_id = row.get("case_id")
        variant = row.get("variant")
        if not isinstance(case_id, str) or not isinstance(variant, str):
            raise ParityComparisonError("parity measurement identity changed")
        key = (case_id, variant)
        if key in rows or key not in expected or row.get("model_id") != "phi3":
            raise ParityComparisonError("parity measurement identity changed")
        if any(row.get(name) != value for name, value in identities[key].items()):
            raise ParityComparisonError("parity measurement differs from the frozen payload")
        nll = row.get("teacher_nll")
        if isinstance(nll, bool) or not isinstance(nll, (int, float)) or not math.isfinite(float(nll)):
            raise ParityComparisonError("teacher NLL is nonfinite")
        for name in (
            "gold_ids", "teacher_argmax_ids", "generated_tokens",
            "generated_token_ids_including_stop", "accepted_eos_ids",
        ):
            values = row.get(name)
            if not isinstance(values, list) or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values
            ):
                raise ParityComparisonError(f"parity {name} changed")
        primary = row.get("primary_eos_id")
        stop = row.get("stop_token_id")
        if isinstance(primary, bool) or not isinstance(primary, int) or primary < 0:
            raise ParityComparisonError("parity primary_eos_id changed")
        if stop is not None and (isinstance(stop, bool) or not isinstance(stop, int) or stop < 0):
            raise ParityComparisonError("parity stop_token_id changed")
        if not isinstance(row.get("terminated"), bool):
            raise ParityComparisonError("parity termination evidence changed")
        if (
            row["gold_ids"][-1] != primary
            or primary not in row["accepted_eos_ids"]
            or (row["terminated"] and (
                stop not in row["accepted_eos_ids"]
                or row["generated_token_ids_including_stop"] != [*row["generated_tokens"], stop]
            ))
            or (not row["terminated"] and (
                stop is not None
                or row["generated_token_ids_including_stop"] != row["generated_tokens"]
            ))
            or len(row["teacher_argmax_ids"]) != len(row["gold_ids"])
        ):
            raise ParityComparisonError("parity token or stop evidence is internally inconsistent")
        geometry = row.get("render_geometry")
        if not isinstance(geometry, Mapping) or any(
            not isinstance(geometry.get(name), str) or len(geometry[name]) != 64
            for name in (
                "prefix_ids_sha256", "suffix_ids_sha256", "gold_ids_sha256",
                "teacher_input_ids_sha256",
            )
        ):
            raise ParityComparisonError("parity rendered-input evidence changed")
        rendered_case = render.get(case_id)
        rendered_variant = (
            rendered_case.get(variant) if isinstance(rendered_case, Mapping) else None
        )
        if not isinstance(rendered_variant, Mapping) or any(
            rendered_variant.get(name) != geometry.get(name)
            for name in (
                "prefix_tokens", "prefix_ids_sha256", "suffix_tokens",
                "suffix_ids_sha256", "gold_tokens_including_eos", "gold_ids_sha256",
            )
        ) or (
            rendered_variant.get("primary_eos_id") != primary
            or rendered_variant.get("accepted_eos_ids") != row["accepted_eos_ids"]
        ):
            raise ParityComparisonError("measurement differs from render-preflight evidence")
        rows[key] = row
    if list(rows) != list(expected):
        raise ParityComparisonError("parity measurement order changed")
    return rows


def _validate_parameter_files(before_path: Path, after_path: Path, result: Mapping[str, Any]) -> None:
    before = _read_object(before_path)
    after = _read_object(after_path)
    if before != after or before.get("finite") is not True:
        raise ParityComparisonError("Phi-3 parameters changed or are nonfinite")
    digest = before.get("manifest_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or result.get("parameter_manifest_sha256") != digest:
        raise ParityComparisonError("Phi-3 parameter manifest binding changed")


def _load_host(
    host: str,
    root: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    expected: Sequence[tuple[str, str]],
    identities: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    phase, local_worker_root = _phase_root(root)
    if (phase / "FAILED.json").exists():
        raise ParityComparisonError(f"{host} has coexisting failure evidence")
    run = _read_object(phase / "RUN.json")
    done = _read_object(phase / "DONE.json")
    exited = _read_object(phase.with_suffix(".exit.json"))
    result_path = phase / "result.json"
    result = _read_object(result_path)
    protocol_sha = file_sha256(protocol_path)
    if (
        run.get("phase") != "parity"
        or run.get("protocol_sha256") != protocol_sha
        or done.get("pid") != run.get("pid")
        or done.get("result_sha256") != file_sha256(result_path)
        or done.get("quality_certified") is not False
        or exited.get("pid") != run.get("pid")
        or exited.get("returncode") != 0
        or exited.get("error") is not None
        or exited.get("driver_running") is not False
        or exited.get("protocol_sha256") != protocol_sha
        or exited.get("quality_certified") is not False
    ):
        raise ParityComparisonError(f"{host} lifecycle evidence changed")
    if (
        result.get("schema") != WORKER_SCHEMA
        or result.get("phase") != "parity"
        or result.get("worker_id") != host
        or result.get("protocol_sha256") != protocol_sha
        or set(result.get("models", {})) != {"phi3"}
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or result.get("training_performed") is not False
        or result.get("parity_gate") is not None
    ):
        raise ParityComparisonError(f"{host} worker result changed")
    resources = result.get("resources_final")
    if (
        not isinstance(resources, Mapping)
        or isinstance(resources.get("own_bytes"), bool)
        or not isinstance(resources.get("own_bytes"), int)
        or resources["own_bytes"] < 0
    ):
        raise ParityComparisonError(f"{host} final resource evidence changed")
    model_path = _resolve_remote_binding(
        result["models"]["phi3"],
        remote_worker_root=str(protocol["output_root"]),
        local_worker_root=local_worker_root,
    )
    model = _read_object(model_path)
    if (
        model.get("schema") != MODEL_SCHEMA
        or model.get("phase") != "parity"
        or model.get("alias") != "phi3"
        or model.get("model_identity") != PHI_IDENTITY
        or model.get("cases") != 4
        or model.get("directions") != 8
        or isinstance(model.get("forward_count"), bool)
        or not isinstance(model.get("forward_count"), int)
        or not 8 <= model["forward_count"] <= 72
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
        raise ParityComparisonError(f"{host} Phi-3 result changed")
    resolved = {
        name: _resolve_remote_binding(
            model.get(name),
            remote_worker_root=str(protocol["output_root"]),
            local_worker_root=local_worker_root,
        )
        for name in ("render_preflight", "parameter_before", "parameter_after", "measurements")
    }
    render = _read_object(resolved["render_preflight"])
    if set(render) != {case_id for case_id, _ in expected}:
        raise ParityComparisonError(f"{host} render-preflight inventory changed")
    for case_id, variants in render.items():
        if not isinstance(variants, Mapping) or not all(variant in variants for variant in VARIANTS):
            raise ParityComparisonError(f"{host} render-preflight variants changed: {case_id}")
    _validate_parameter_files(resolved["parameter_before"], resolved["parameter_after"], model)
    rows = _read_rows(resolved["measurements"], expected, identities, render)
    evidence = {
        "protocol_sha256": protocol_sha,
        "result_sha256": file_sha256(result_path),
        "model_result_sha256": file_sha256(model_path),
        "measurements_sha256": file_sha256(resolved["measurements"]),
        "render_preflight_sha256": file_sha256(resolved["render_preflight"]),
        "parameter_manifest_sha256": model["parameter_manifest_sha256"],
        "model_identity": PHI_IDENTITY,
        "returncode": 0,
        "directions": 8,
        "forward_count": model["forward_count"],
        "strict_zero_cleanup": True,
    }
    return evidence, rows


def compare_parity(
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
        raise ParityComparisonError("hosts do not bind the same frozen parity data")
    lineage = _validate_phi_manifest(gh_protocol["manifest"], gh_protocol_path)
    expected, identities = _expected_inventory(gh_payload)
    gh_evidence, gh_rows = _load_host(
        "gh200", gh_root, gh_protocol_path, gh_protocol, expected, identities
    )
    h100_evidence, h100_rows = _load_host(
        "h100", h100_root, h100_protocol_path, h100_protocol, expected, identities
    )
    details = []
    checks = {
        "complete_inventory": True,
        "identical_gold_ids": True,
        "identical_render_input_ids": True,
        "identical_primary_and_accepted_eos": True,
        "identical_generated_ids": True,
        "identical_termination": True,
        "identical_teacher_argmax": True,
        "maximum_abs_nll_delta": True,
        "identical_parameter_manifest": (
            gh_evidence["parameter_manifest_sha256"]
            == h100_evidence["parameter_manifest_sha256"]
        ),
        "frozen_model_lineage": (
            gh_evidence["model_identity"] == h100_evidence["model_identity"] == PHI_IDENTITY
        ),
    }
    max_delta = 0.0
    for case_id, variant in expected:
        gh = gh_rows[(case_id, variant)]
        h100 = h100_rows[(case_id, variant)]
        geometry_keys = (
            "prefix_ids_sha256", "suffix_ids_sha256", "gold_ids_sha256",
            "teacher_input_ids_sha256",
        )
        gold = gh["gold_ids"] == h100["gold_ids"]
        geometry = all(
            gh["render_geometry"][name] == h100["render_geometry"][name]
            for name in geometry_keys
        )
        eos = (
            gh["primary_eos_id"] == h100["primary_eos_id"]
            and gh["accepted_eos_ids"] == h100["accepted_eos_ids"]
        )
        generated = (
            gh["generated_tokens"] == h100["generated_tokens"]
            and gh["generated_token_ids_including_stop"]
            == h100["generated_token_ids_including_stop"]
            and gh["stop_token_id"] == h100["stop_token_id"]
        )
        termination = gh["terminated"] == h100["terminated"]
        argmax = gh["teacher_argmax_ids"] == h100["teacher_argmax_ids"]
        delta = abs(float(gh["teacher_nll"]) - float(h100["teacher_nll"]))
        max_delta = max(max_delta, delta)
        within_nll = delta <= float(CRITERIA["maximum_abs_nll_delta"])
        checks["identical_gold_ids"] &= gold
        checks["identical_render_input_ids"] &= geometry
        checks["identical_primary_and_accepted_eos"] &= eos
        checks["identical_generated_ids"] &= generated
        checks["identical_termination"] &= termination
        checks["identical_teacher_argmax"] &= argmax
        checks["maximum_abs_nll_delta"] &= within_nll
        details.append({
            "case_id": case_id,
            "variant": variant,
            "gh200_teacher_nll": float(gh["teacher_nll"]),
            "h100_teacher_nll": float(h100["teacher_nll"]),
            "absolute_teacher_nll_delta": delta,
            "gold_ids_equal": gold,
            "render_input_ids_equal": geometry,
            "primary_and_accepted_eos_equal": eos,
            "generated_ids_equal": generated,
            "termination_equal": termination,
            "teacher_argmax_equal": argmax,
            "nll_within_tolerance": within_nll,
        })
    passed = all(checks.values())
    failed_checks = [name for name, value in checks.items() if not value]
    return {
        "schema": SCHEMA,
        "passed": passed,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "comparator_sha256": file_sha256(Path(__file__)),
        "protocol_sha256s": [file_sha256(gh_protocol_path), file_sha256(h100_protocol_path)],
        "data_sha256": gh_protocol["data"]["sha256"],
        "manifest_sha256": gh_protocol["manifest"]["sha256"],
        "criteria": dict(CRITERIA),
        "hosts": {"gh200": gh_evidence, "h100": h100_evidence},
        "model_lineage": {
            **lineage,
            "parameter_manifest_sha256s": {
                "gh200": gh_evidence["parameter_manifest_sha256"],
                "h100": h100_evidence["parameter_manifest_sha256"],
            },
        },
        "checks": checks,
        "failed_checks": failed_checks,
        "details": {
            "directions": details,
            "maximum_observed_abs_nll_delta": max_delta,
            "failed_checks": failed_checks,
            "all_checks_passed": passed,
        },
    }


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists() or not path.parent.is_dir():
        raise ParityComparisonError("comparison output must be a new file in an existing directory")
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
    result = compare_parity(
        args.gh_root, args.h100_root, args.gh_protocol, args.h100_protocol
    )
    _write_new(args.output, result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "sha256": file_sha256(args.output),
        "passed": result["passed"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
