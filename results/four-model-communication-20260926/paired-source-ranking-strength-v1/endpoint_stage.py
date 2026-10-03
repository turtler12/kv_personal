"""Production bridge for the fresh rank1/rank4 TRAIN endpoint diagnostic."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping


RANK1_SHA256 = "cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b"
ROLES = ("rank1", "rank4")


class EndpointStageError(RuntimeError):
    """The endpoint runtime, checkpoint, diagnostic, or cleanup contract changed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path, record: Any) -> None:
    if (
        not isinstance(record, Mapping)
        or set(record) != {"path", "sha256", "bytes"}
        or path.resolve() != Path(str(record["path"])).resolve()
        or not path.is_file()
        or path.stat().st_size != record["bytes"]
        or _sha256(path) != record["sha256"]
    ):
        raise EndpointStageError(f"endpoint input binding changed: {path}")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as stream:
        for line in stream:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise EndpointStageError("rank1 margin row is not an object")
            rows.append(value)
    if len(rows) != 58:
        raise EndpointStageError("rank1 margin inventory changed")
    return rows


def _append(stream: Any, value: Mapping[str, Any]) -> None:
    stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _checkpoint_evidence(
    torch: Any,
    device: Any,
    campaign: Any,
    path: Path,
    binding: Mapping[str, Any],
    result: Mapping[str, Any],
    role: str,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    _binding(path, binding)
    adapter, saved = campaign.load_adapter(
        path, "cuda:0",
        source_identity=result["source_identity"], target_identity=result["target_identity"],
    )
    checkpoint = result.get("checkpoint")
    adapter_record = result.get("adapter", {})
    expected_manifest = adapter_record.get("state_manifest")
    actual_manifest = device.parameter_manifest(torch, adapter)
    expected_arm = "broad" if role == "rank1" else "rank4"
    expected_schema = (
        "paired-source-coverage-training-stage-result/v1"
        if role == "rank1"
        else "paired-source-ranking-strength-training-stage-result/v1"
    )
    if (
        saved.get("schema") != "mesh-directed-adapter/v2"
        or saved.get("step") != 116
        or any("optim" in key.lower() for key in saved)
        or result.get("schema") != expected_schema
        or not isinstance(checkpoint, Mapping)
        or Path(str(checkpoint.get("path", ""))).resolve() != path.resolve()
        or checkpoint.get("sha256") != binding["sha256"]
        or checkpoint.get("bytes") != binding["bytes"]
        or checkpoint.get("step") != 116
        or checkpoint.get("source_identity") != result.get("source_identity")
        or checkpoint.get("target_identity") != result.get("target_identity")
        or checkpoint.get("state_manifest") != expected_manifest
        or actual_manifest != expected_manifest
        or adapter_record.get("dtype") != "torch.float32"
        or adapter_record.get("device") != "cuda:0"
        or adapter_record.get("finite") is not True
        or result.get("arm") != expected_arm
        or result.get("updates") != 116
        or result.get("parent_checkpoint_sha256")
        != "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
    ):
        raise EndpointStageError(f"{role} checkpoint lineage or state changed")
    adapter.eval().requires_grad_(False)
    return adapter, saved, actual_manifest


def _maximum_prefix(prepared: Mapping[str, Any]) -> int:
    values = [
        int(variant["target_geometry"]["prefix_ids"]["count"])
        for pair in prepared["pairs"] for variant in pair["variants"].values()
    ]
    if len(values) != 58 or min(values) < 1:
        raise EndpointStageError("prepared target-prefix inventory changed")
    return max(values)


def run_endpoint_stage(
    output: Path,
    plan: Mapping[str, Any],
    core: Mapping[str, Any],
    device: Any,
    pilot_runtime: Any,
    prepared: Mapping[str, Any],
    capture_manifest_path: Path,
    endpoints: Mapping[str, Mapping[str, Any]],
    rank1_margin_binding: Mapping[str, Any],
    *,
    coverage_stage: Any,
    endpoint_diagnostic: Any,
) -> dict[str, Any]:
    """Load one recipient and sequentially measure the two immutable endpoints."""

    import torch

    if not output.is_dir() or set(endpoints) != set(ROLES):
        raise EndpointStageError("diagnostic output or endpoint roles changed")
    rows_path = output / "endpoint-diagnostic.jsonl"
    if rows_path.exists():
        raise EndpointStageError("refusing to overwrite endpoint diagnostic")
    runtime = adapter = pairs = bridge = None
    handles: tuple[Any, ...] = ()
    primary_error: BaseException | None = None
    cleanup_record: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    try:
        runtime = device.build_runtime(plan, core, output, "recipient")
        coverage_stage._validate_recipient_runtime(runtime)
        if any(parameter.requires_grad for parameter in runtime.model.parameters()):
            raise EndpointStageError("recipient model is not frozen")
        frozen_before = device.parameter_manifest(torch, runtime.model)
        modules = dict(core)
        modules["pair_train"] = core["pair_train"]
        pairs, capture_manifest = coverage_stage._load_pairs(
            torch, modules, runtime, prepared, capture_manifest_path
        )
        audit = coverage_stage._audit_state()
        handles = tuple(pilot_runtime._install_forward_audit(torch, runtime, audit))
        bridge = coverage_stage._pair_runtime(torch, modules, runtime)
        margin_path = Path(str(rank1_margin_binding["path"]))
        _binding(margin_path, rank1_margin_binding)
        frozen_margins = _read_rows(margin_path)
        rows: list[dict[str, Any]] = []
        manifests = {}
        with rows_path.open("x") as stream:
            for role in ROLES:
                record = endpoints[role]
                path = Path(str(record["checkpoint"]["path"]))
                result_path = Path(str(record["result"]["path"]))
                _binding(result_path, record["result"])
                result = json.loads(result_path.read_text())
                if (
                    result.get("prepared_sha256") != prepared.get("prepared_sha256")
                    or result.get("capture_manifest_sha256")
                    != capture_manifest.get("manifest_sha256")
                ):
                    raise EndpointStageError(f"{role} prepared/capture lineage changed")
                adapter, _saved, before = _checkpoint_evidence(
                    torch, device, core["mesh_campaign"], path,
                    record["checkpoint"], result, role,
                )
                measured = endpoint_diagnostic._measure_endpoint(
                    torch, core["pair_train"], bridge, adapter, pairs, role
                )
                runtime.sync()
                after = device.parameter_manifest(torch, adapter)
                if before != after:
                    raise EndpointStageError("endpoint measurement changed adapter parameters")
                if role == "rank1":
                    endpoint_diagnostic._replay_rank1(measured, frozen_margins, 1e-5)
                for row in measured:
                    _append(stream, row)
                rows.extend(measured)
                manifests[role] = before
                adapter.cpu()
                adapter = None
                gc.collect()
                runtime.sync()
        expected_audit = {
            "forward_calls": 348,
            "teacher_training_calls": 116,
            "mapped_training_calls": 0,
            "mapped_evaluation_calls": 232,
            "native_evaluation_calls": 0,
            "cached_gradient_calls": 0,
            "cached_evaluation_calls": 232,
            "uncached_calls": 116,
            "maximum_cache_tokens": _maximum_prefix(prepared),
            "cache_connected_tensors": 0,
            "cache_total_tensors": 0,
        }
        if any(audit.get(key) != value for key, value in expected_audit.items()):
            raise EndpointStageError("endpoint forward or cache audit changed")
        if device.parameter_manifest(torch, runtime.model) != frozen_before:
            raise EndpointStageError("endpoint diagnostic changed recipient parameters")
        if len(rows) != 116 or any(
            not math.isfinite(float(row[key]))
            for row in rows for key in ("own_nll", "crossed_nll", "margin", "teacher_kl")
        ):
            raise EndpointStageError("endpoint diagnostic row inventory changed")
        summary = {
            "schema": "paired-source-ranking-strength-endpoint-stage-result/v1",
            "rows": 116, "directions_per_checkpoint": 58,
            "teacher_forwards_per_checkpoint": 58,
            "mapped_forwards_per_checkpoint": 116,
            "total_diagnostic_forwards": 348,
            "total_study_forwards_including_rank4_training": 1160,
            "rank1_replay_tolerance": 1e-5,
            "rank1_checkpoint_sha256": endpoints["rank1"]["checkpoint"]["sha256"],
            "rank4_checkpoint_sha256": endpoints["rank4"]["checkpoint"]["sha256"],
            "rows_file": {
                "path": str(rows_path.resolve()), "sha256": _sha256(rows_path),
                "bytes": rows_path.stat().st_size,
            },
            "capture_manifest_sha256": capture_manifest["manifest_sha256"],
            "prepared_sha256": prepared["prepared_sha256"],
            "parameter_manifests": manifests,
            "frozen_recipient_manifest": frozen_before,
            "forward_audit": audit,
            "quality_certified": False, "promotion_allowed": False,
        }
    except BaseException as error:
        primary_error = error
    finally:
        teardown_errors: list[BaseException] = []
        for handle in handles:
            try:
                handle.remove()
            except BaseException as error:
                teardown_errors.append(error)
        handles = ()
        adapter = bridge = pairs = runtime = None
        gc.collect()
        try:
            cleanup_record = device.cleanup(plan, output, "diagnostic", final=True)
        except BaseException as error:
            teardown_errors.append(error)
        if cleanup_record is None:
            teardown_errors.append(EndpointStageError(
                "endpoint stage cleanup produced no evidence"
            ))
        elif (
            cleanup_record.get("allocated_after_cublas_clear") != 0
            or cleanup_record.get("reserved_after_cleanup") != 0
        ):
            teardown_errors.append(EndpointStageError(
                "endpoint stage retained CUDA allocation or reservation"
            ))
        if primary_error is not None:
            teardown_errors.insert(0, primary_error)
        if teardown_errors:
            detail = "; ".join(
                f"{type(error).__name__}: {error}" for error in teardown_errors
            )
            raise EndpointStageError(detail) from teardown_errors[0]
    if summary is None or cleanup_record is None:
        raise EndpointStageError("endpoint stage ended without evidence")
    summary["final_cleanup"] = cleanup_record
    return summary


__all__ = ["EndpointStageError", "run_endpoint_stage"]
